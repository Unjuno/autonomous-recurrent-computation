"""Small standard GRU baseline (H15/R16 pilot)."""
from __future__ import annotations
import torch
import torch.nn as nn


class GRUBaseline(nn.Module):
    def __init__(self, hidden=8, horizon=6):
        super().__init__()
        self.horizon = horizon
        self.gru = nn.GRU(2, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)
        self.out_steps = [1, 3, 5]

    def forward(self, raw):
        # raw (B,2) repeated at every step; readout at steps 2/4/6
        x = raw.unsqueeze(1).repeat(1, self.horizon, 1)
        out, _ = self.gru(x)
        return self.head(out[:, self.out_steps, :]).squeeze(-1)
