"""Hybrid fixed-window causal attention + dense multi-matrix recurrence (derived).

Content-based local attention over the last `window` bottleneck token embeddings
(rank da) is concatenated to the current embedding before input projection, so
the model has a constant-size rolling token window (no growing KV cache) plus
the recurrent state. Budget-controlled for D=310, e_in=32, M=2, I=2, da=16.
Derived architecture only; NOT Original ARC.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class HybridAttnStepLM(nn.Module):
    def __init__(self, vocab: int = 256, D: int = 310, n_mats: int = 2,
                 inner_steps: int = 2, e_in: int = 32, attn_da: int = 16,
                 window: int = 8, feedback: float = 1.0, seed: int = 0):
        super().__init__()
        self.vocab, self.D, self.n_mats, self.inner = vocab, int(D), int(n_mats), int(inner_steps)
        self.e_in, self.da, self.window = int(e_in), int(attn_da), int(window)
        self.feedback = float(feedback)
        g = torch.Generator().manual_seed(int(seed))
        self.emb = nn.Embedding(vocab, self.e_in)
        self.wq = nn.Linear(self.e_in, self.da, bias=False)
        self.wk = nn.Linear(self.e_in, self.da, bias=False)
        self.wv = nn.Linear(self.e_in, self.da, bias=False)
        self.inp = nn.Linear(self.e_in + self.da, self.D, bias=False)
        mats = []
        for _ in range(self.n_mats):
            q, _ = torch.linalg.qr(torch.randn(self.D, self.D, generator=g))
            mats.append(q)
        self.W = nn.Parameter(torch.stack(mats, 0))
        self.gamma = nn.Parameter(torch.ones(self.D))
        self.head = nn.Linear(self.D, vocab, bias=True)
        self.register_buffer("causal_mask", torch.zeros(1, 1, 1, 1), persistent=False)

    def params(self):
        return (256 * self.e_in + self.D * (self.e_in + self.da)
                + 3 * self.e_in * self.da + self.n_mats * self.D * self.D
                + self.D + self.D * 256 + 256)

    def mac_per_token(self):
        # average attended positions over a seq64 forward pass
        T = 64
        w = min(T, self.window)
        avg_att = (w * (w + 1) / 2.0 + (T - w) * w) / T
        attn_mac = 3 * self.e_in * self.da + 2 * self.da * avg_att
        return int(round(self.inner * self.D * self.D + self.D * (self.e_in + self.da)
                         + self.D * 256 + attn_mac))

    def forward(self, tokens):
        b, t = tokens.shape
        x = self.emb(tokens)
        q = self.wq(x)
        k = self.wk(x)
        v = self.wv(x)
        scores = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(self.da)
        idx = torch.arange(t, device=tokens.device)
        diff = idx[None, :] - idx[:, None]  # j - i
        allowed = (diff <= 0) & (diff > -self.window)
        scores = scores.masked_fill(~allowed[None, :, :], -1e9)
        probs = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v)
        inp = torch.cat([x, ctx], dim=-1)
        tok_adds = self.inp(inp)
        h = torch.zeros(b, self.D, device=tokens.device)
        logits = []
        for step_t in range(t):
            h = h + tok_adds[:, step_t]
            fb_vec = torch.zeros(b, self.D, device=tokens.device)
            for i in range(self.inner):
                z = h @ self.W[i % self.n_mats].t() + self.feedback * fb_vec
                z = z * torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.gamma
                h = F.gelu(z)
                bits = (h[:, 12:14:2] - h[:, 13:15:2]) / math.sqrt(2.0)
                fb_vec = torch.zeros(b, self.D, device=tokens.device)
                fb_vec[:, :1] = bits
            logits.append(self.head(h))
        return torch.stack(logits, dim=1)
