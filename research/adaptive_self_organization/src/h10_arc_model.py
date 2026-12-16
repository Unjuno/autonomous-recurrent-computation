"""ARC-style fixed-state dense recurrent model with optional JEPA predictor (H10/R11 proxy)."""
from __future__ import annotations
import math
import torch
import torch.nn as nn


def phi(z: torch.Tensor) -> torch.Tensor:
    safe_lo = torch.minimum(z, torch.full_like(z, -0.5))
    safe_hi = torch.maximum(z, torch.full_like(z, 0.5))
    lo = -1.0 + 0.625 / (1.0 + 0.8 * (-0.5 - safe_lo))
    hi = 1.0 - 0.375 / (1.0 + 4.0 * (safe_hi - 0.5))
    mid = z + 0.5 * z * z
    return torch.where(z < -0.5, lo, torch.where(z > 0.5, hi, mid))


class ArcJepaNet(nn.Module):
    def __init__(self, width: int = 14, pred_hidden: int = 16, horizon: int = 6):
        super().__init__()
        self.width, self.horizon = width, horizon
        self.W = nn.Parameter(torch.randn(width, width) * 0.1)
        self.pred = nn.Sequential(nn.Linear(width, pred_hidden), nn.Tanh(), nn.Linear(pred_hidden, width))

    def forward_raw(self, raw: torch.Tensor):
        # raw (B,2)->outputs (B,3) at steps 2,4,6 and states (steps+1) list
        B = raw.shape[0]
        h = torch.zeros(B, self.width, dtype=self.W.dtype, device=raw.device)
        h[:, 0] = 0.5 * raw[:, 0]
        h[:, 1] = 0.5 * raw[:, 1]
        states = []
        outs = []
        for step in range(1, self.horizon + 1):
            h = phi(h @ self.W.T)
            states.append(h)
            if step in (2, 4, 6):
                outs.append((h[:, 12] - h[:, 13]) / math.sqrt(2.0))
        return torch.stack(outs, dim=1), states
