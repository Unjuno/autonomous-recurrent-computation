"""Small standard Transformer encoder baseline (H15/R16 pilot)."""
from __future__ import annotations
import torch
import torch.nn as nn


class TransformerBaseline(nn.Module):
    def __init__(self, d_model=8, nhead=2, ff=16, horizon=6):
        super().__init__()
        self.horizon = horizon
        self.embed = nn.Linear(2, d_model)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=ff,
                                           dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Linear(d_model, 1)
        self.out_steps = [1, 3, 5]

    def forward(self, raw):
        x = self.embed(raw.unsqueeze(1).repeat(1, self.horizon, 1))
        out = self.enc(x)
        return self.head(out[:, self.out_steps, :]).squeeze(-1)
