"""Linear-attention / delta-rule matrix-state recurrent byte LM (derived).

Per token (vectorized projections over T, sequential small state update):
  x_t = emb(token) in R^e
  q_t,k_t in R^{H x dk}, v_t in R^{H x dv}
  state S_t in R^{H x dk x dv}
    linear: S_t = lambda * S_{t-1} + k_t v_t^T
    delta : err = v_t - k_t^T S_{t-1}; S_t = lambda*S_{t-1} + beta k_t err^T
  read: y_t = q_t^T S_t  (per head, concat => H*dv)
  y_t *= sigmoid(g_t) if out_gate; optional RMSNorm; logits= head(y_t)
Fixed state H*dk*dv floats, no KV cache / positional embeddings.
Derived architecture only; NOT Original ARC.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn


class LinearAttnStepLM(nn.Module):
    def __init__(self, vocab: int = 256, e_in: int = 32, H: int = 8,
                 dk: int = 64, dv: int = 64, out_gate: bool = True,
                 rms_y: bool = True, decay: bool = True, delta: bool = False,
                 gate_bias: float = 0.0, seed: int = 0):
        super().__init__()
        self.vocab = int(vocab)
        self.e_in, self.H, self.dk, self.dv = int(e_in), int(H), int(dk), int(dv)
        self.out_gate, self.rms_y, self.decay, self.delta = bool(out_gate), bool(rms_y), bool(decay), bool(delta)
        self.emb = nn.Embedding(vocab, self.e_in)
        self.wq = nn.Linear(self.e_in, self.H * self.dk, bias=False)
        self.wk = nn.Linear(self.e_in, self.H * self.dk, bias=False)
        self.wv = nn.Linear(self.e_in, self.H * self.dv, bias=False)
        if self.out_gate:
            self.wg = nn.Linear(self.e_in, self.H * self.dv, bias=True)
            with torch.no_grad():
                self.wg.bias.fill_(gate_bias)
        if self.decay:
            self.decay_logit = nn.Parameter(torch.full((self.H,), 2.0))
        if self.delta:
            self.beta_logit = nn.Parameter(torch.zeros(self.H))
        if self.rms_y:
            self.gamma = nn.Parameter(torch.ones(self.H * self.dv))
        self.head = nn.Linear(self.H * self.dv, vocab, bias=True)

    def params(self):
        p = 256 * self.e_in
        p += self.e_in * self.H * self.dk * 2
        p += self.e_in * self.H * self.dv
        if self.out_gate:
            p += self.e_in * self.H * self.dv + self.H * self.dv
        if self.decay:
            p += self.H
        if self.delta:
            p += self.H
        if self.rms_y:
            p += self.H * self.dv
        p += self.H * self.dv * 256 + 256
        return p

    def mac_per_token(self):
        mac = self.e_in * self.H * (2 * self.dk + self.dv)
        if self.out_gate:
            mac += self.e_in * self.H * self.dv
        mac += (3 if self.delta else 2) * self.H * self.dk * self.dv
        mac += self.H * self.dv * 256
        return mac

    def forward(self, tokens):
        b, t = tokens.shape
        dev = tokens.device
        x = self.emb(tokens)  # (B,T,e)
        q = self.wq(x).view(b, t, self.H, self.dk)
        k = self.wk(x).view(b, t, self.H, self.dk)
        v = self.wv(x).view(b, t, self.H, self.dv)
        if self.out_gate:
            g = torch.sigmoid(self.wg(x)).view(b, t, self.H, self.dv)
        if self.decay:
            lam = torch.sigmoid(self.decay_logit).view(1, self.H, 1, 1)
        else:
            lam = 1.0
        if self.delta:
            beta = torch.sigmoid(self.beta_logit).view(1, self.H, 1, 1)
        S = torch.zeros(b, self.H, self.dk, self.dv, device=dev)
        ys = []
        for step in range(t):
            kt = k[:, step]  # (B,H,dk)
            vt = v[:, step]  # (B,H,dv)
            qt = q[:, step]
            if self.delta:
                pred = torch.einsum("bhk,bhkv->bhv", kt, S)
                err = vt - pred
                S = lam * S + beta * torch.einsum("bhk,bhv->bhkv", kt, err)
            else:
                S = lam * S + torch.einsum("bhk,bhv->bhkv", kt, vt)
            y = torch.einsum("bhk,bhkv->bhv", qt, S)
            if self.out_gate:
                y = y * g[:, step]
            ys.append(y)
        Y = torch.stack(ys, dim=1).reshape(b, t, self.H * self.dv)
        if self.rms_y:
            Y = Y * torch.rsqrt(Y.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.gamma
        return self.head(Y)
