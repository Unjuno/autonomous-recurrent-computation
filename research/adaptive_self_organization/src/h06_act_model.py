"""Activation-variant coupled ARC core for the tuning study (phi base, tanh, gelu)."""
from __future__ import annotations
import math
import torch
import torch.nn as nn

from src.h10_arc_jepa_v2_model import phi as phi_base


class CoupledActivationARC(nn.Module):
    """ARC-style fixed-state dense recurrence with a selectable activation."""

    def __init__(self, width: int = 14, horizon: int = 6, seed: int = 0, activation: str = "phi", read_steps=(2, 4, 6)):
        super().__init__()
        self.width, self.horizon = int(width), int(horizon)
        self.read_steps = tuple(int(v) for v in read_steps)
        self.activation = activation
        g = torch.Generator().manual_seed(int(seed))
        q, _ = torch.linalg.qr(torch.randn(width, width, generator=g))
        self.W = nn.Parameter(q)

    def _act(self, z):
        if self.activation == "tanh":
            return torch.tanh(z)
        if self.activation == "gelu":
            return torch.nn.functional.gelu(z)
        return phi_base(z)

    def forward(self, x):
        h = x
        outs = []
        for step in range(1, self.horizon + 1):
            h = self._act(h @ self.W.T)
            if step in self.read_steps:
                outs.append((h[:, 12] - h[:, 13]) / math.sqrt(2.0))
        return torch.stack(outs, dim=1)
