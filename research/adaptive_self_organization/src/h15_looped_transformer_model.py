"""Minimal looped Transformer baseline for H15/R16 pilot (PyTorch)."""
from __future__ import annotations
import torch
import torch.nn as nn


class LoopedTransformer(nn.Module):
    def __init__(self, n_tokens: int = 14, d_model: int = 4, mlp: int = 8, horizon: int = 6):
        super().__init__()
        self.n_tokens, self.d_model, self.horizon = n_tokens, d_model, horizon
        self.in_proj = nn.Linear(1, d_model)
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, d_model))
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attn_out = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp1 = nn.Linear(d_model, mlp)
        self.mlp2 = nn.Linear(mlp, d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x_scalar: torch.Tensor) -> torch.Tensor:
        # x_scalar: (B, N) -> outputs (B, 3) at loop times 2,4,6 (zero-based 1,3,5)
        h = self.in_proj(x_scalar.unsqueeze(-1)) + self.pos
        outs = []
        for step in range(self.horizon):
            a = self.ln1(h)
            qkv = self.qkv(a)
            q, k, v = qkv.chunk(3, dim=-1)
            scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_model ** 0.5)
            attn = torch.softmax(scores, dim=-1)
            h = h + self.attn_out(torch.matmul(attn, v))
            h = h + self.mlp2(torch.nn.functional.gelu(self.mlp1(self.ln2(h))))
            if step in (1, 3, 5):
                outs.append(self.head(h.mean(dim=1)))
        return torch.cat(outs, dim=-1)
