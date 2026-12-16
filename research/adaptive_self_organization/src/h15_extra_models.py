"""Minimal extra recurrence baselines for H15/R16/R17 pilot v1."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelectiveSSMBaseline(nn.Module):
    """Tiny selective diagonal SSM (S6/Mamba-inspired, not full Mamba)."""

    def __init__(self, d=16, horizon=6):
        super().__init__()
        self.d = int(d)
        self.horizon = int(horizon)
        self.inp = nn.Linear(2, self.d)
        self.dt_proj = nn.Linear(2, self.d)
        self.head = nn.Linear(self.d, 1)
        self.out_steps = [1, 3, 5]

    def forward(self, raw):
        B = raw.shape[0]
        h = raw.new_zeros(B, self.d)
        outs = []
        for t in range(self.horizon):
            u = F.silu(self.inp(raw))
            g = torch.exp(-F.softplus(self.dt_proj(raw)))
            h = g * h + (1.0 - g) * u
            if t in self.out_steps:
                outs.append(self.head(h).squeeze(-1))
        return torch.stack(outs, dim=1)


class GatedDecayRNNBaseline(nn.Module):
    """Tiny RWKV-style gated-decay recurrence (minimal, not full RWKV)."""

    def __init__(self, d=16, horizon=6):
        super().__init__()
        self.d = int(d)
        self.horizon = int(horizon)
        self.k_proj = nn.Linear(2, self.d)
        self.v_proj = nn.Linear(2, self.d)
        self.w_log = nn.Parameter(torch.zeros(self.d))
        self.head = nn.Linear(self.d, 1)
        self.out_steps = [1, 3, 5]

    def forward(self, raw):
        B = raw.shape[0]
        h = raw.new_zeros(B, self.d)
        decay = torch.sigmoid(self.w_log)
        outs = []
        for t in range(self.horizon):
            k = torch.sigmoid(self.k_proj(raw))
            v = F.silu(self.v_proj(raw))
            h = decay * h + k * v
            if t in self.out_steps:
                outs.append(self.head(h).squeeze(-1))
        return torch.stack(outs, dim=1)
