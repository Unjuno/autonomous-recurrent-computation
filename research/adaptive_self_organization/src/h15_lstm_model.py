"""Small standard LSTM baseline (H15/R16 pilot)."""
from __future__ import annotations
import torch
import torch.nn as nn


class LSTMBaseline(nn.Module):
    def __init__(self, hidden=8, horizon=6):
        super().__init__()
        self.horizon = horizon
        self.lstm = nn.LSTM(2, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)
        self.out_steps = [1, 3, 5]

    def forward(self, raw):
        x = raw.unsqueeze(1).repeat(1, self.horizon, 1)
        out, _ = self.lstm(x)
        return self.head(out[:, self.out_steps, :]).squeeze(-1)
