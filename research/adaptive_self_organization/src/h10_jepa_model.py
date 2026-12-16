"""Minimal JEPA-style two-view quadratic model (H10/R11 proxy)."""
from __future__ import annotations
import torch
import torch.nn as nn


class JepaNet(nn.Module):
    def __init__(self, latent: int = 8):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, latent))
        self.pred = nn.Sequential(nn.Linear(latent, 16), nn.Tanh(), nn.Linear(16, latent))
        self.head_a = nn.Linear(latent, 1)
        self.head_b = nn.Linear(latent, 1)

    def encode(self, x):
        return self.enc(x)

    def forward(self, x):
        z = self.enc(x)
        return z, self.pred(z), self.head_a(z)[:, 0], self.head_b(z)[:, 0]
