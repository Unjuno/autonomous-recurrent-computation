"""Minimal fixed-state token-I/O parity prototype (H11/R14/R15 pilot)."""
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


class TokenParityRNN(nn.Module):
    def __init__(self, width: int = 14, init_scale: float = 0.2):
        super().__init__()
        self.width = width
        self.W = nn.Parameter(torch.randn(width, width) * init_scale)
        self.E = nn.Parameter(torch.randn(2, width) * init_scale)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (B, L) long in {0,1}
        B, L = tokens.shape
        h = torch.zeros(B, self.width, dtype=tokens.dtype if False else self.W.dtype, device=tokens.device)
        for t in range(L):
            h = phi(h @ self.W.T + self.E[tokens[:, t]])
        return (h[:, 12] - h[:, 13]) / math.sqrt(2.0)
