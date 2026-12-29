"""Low-rank dense-transition recurrent byte LM (derived architecture family).

Same step-LM skeleton as MultiMatrixStepLM (input bottleneck, feedback bit,
RMSNorm preactivation, GELU, untied head) but each dense D x D transition is
factored as W_i = U_i V_i with U_i (D x r), V_i (r x D):
    z = (h V_i^T) U_i^T
This trades transition rank/budget for a larger state dimension D (or more
matrices / inner steps) at equal MAC and parameter cost.
Fixed-size state D floats, no KV cache, no positional embeddings.
Derived architecture only; NOT Original ARC.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LowRankMMStepLM(nn.Module):
    def __init__(self, vocab: int = 256, D: int = 384, r: int = 64,
                 n_mats: int = 3, inner_steps: int = 3, e_in: int = 32,
                 feedback: float = 1.0, seed: int = 0,
                 activation: str = "gelu"):
        super().__init__()
        self.D, self.r = int(D), int(r)
        self.n_mats, self.inner = int(n_mats), int(inner_steps)
        self.e_in = int(e_in)
        self.feedback = float(feedback)
        if activation == "gelu":
            self.act = F.gelu
        elif activation == "swish":
            self.act = F.silu
        else:
            raise ValueError(activation)
        g = torch.Generator().manual_seed(int(seed))
        self.emb = nn.Embedding(vocab, self.e_in)
        self.inp = nn.Linear(self.e_in, self.D, bias=False)
        # Low-rank factors: W_i = U_i V_i, U (D,r), V (r,D)
        U = torch.empty(self.n_mats, self.D, self.r)
        V = torch.empty(self.n_mats, self.r, self.D)
        for i in range(self.n_mats):
            # init so W = U V has ~orthogonal-like scale: Var(W)=1/D
            u = torch.randn(self.D, self.r, generator=g) / math.sqrt(self.D)
            v = torch.randn(self.r, self.D, generator=g) / math.sqrt(self.r)
            U[i], V[i] = u, v
        self.U = nn.Parameter(U)
        self.V = nn.Parameter(V)
        self.gamma = nn.Parameter(torch.ones(self.D))
        self.head = nn.Linear(self.D, vocab, bias=True)

    def params(self):
        p = 256 * self.e_in + self.e_in * self.D
        p += self.n_mats * 2 * self.D * self.r
        p += self.D
        p += self.D * 256 + 256
        return p

    def mac_per_token(self):
        return (self.inner * 2 * self.D * self.r
                + self.D * self.e_in + self.D * 256)

    def forward(self, tokens):
        b, t = tokens.shape
        dev = tokens.device
        h = torch.zeros(b, self.D, device=dev)
        logits = []
        for step_tok in range(t):
            h = h + self.inp(self.emb(tokens[:, step_tok]))
            fb_vec = torch.zeros(b, self.D, device=dev)
            for i in range(self.inner):
                m = i % self.n_mats
                U, V = self.U[m], self.V[m]
                z = (h @ V.T) @ U.T + self.feedback * fb_vec
                z = z * torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.gamma
                h = self.act(z)
                bits = (h[:, 12:14:2] - h[:, 13:15:2]) / math.sqrt(2.0)
                fb_vec = torch.zeros(b, self.D, device=dev)
                fb_vec[:, :1] = bits
            logits.append(self.head(h))
        return torch.stack(logits, dim=1)
