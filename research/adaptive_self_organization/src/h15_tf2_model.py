"""Small 2-layer Transformer encoder regression baseline with learned positional embeddings."""
from __future__ import annotations
import torch
import torch.nn as nn


class Transformer2LBaseline(nn.Module):
    def __init__(self, d_model=16, nhead=2, ff=32, horizon=6, nlayers=2):
        super().__init__()
        self.horizon = int(horizon)
        self.d_model = int(d_model)
        self.embed = nn.Linear(2, self.d_model)
        self.pos = nn.Parameter(torch.randn(1, self.horizon, self.d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model=self.d_model, nhead=nhead, dim_feedforward=ff,
                                           dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=nlayers, enable_nested_tensor=False)
        self.head = nn.Linear(self.d_model, 1)
        self.out_steps = [1, 3, 5]

    def forward(self, raw):
        x = self.embed(raw.unsqueeze(1).repeat(1, self.horizon, 1)) + self.pos
        out = self.enc(x)
        return self.head(out[:, self.out_steps, :]).squeeze(-1)
