"""Tiny fixed-state token-I/O model for H11/R14/R15 language prototypes."""
from __future__ import annotations
import math
import torch
import torch.nn as nn


def phi(z):
    lo_z = torch.minimum(z, torch.full_like(z, -0.5))
    hi_z = torch.maximum(z, torch.full_like(z, 0.5))
    lo = -1.0 + 0.625 / (1.0 + 0.8 * (-0.5 - lo_z))
    hi = 1.0 - 0.375 / (1.0 + 4.0 * (hi_z - 0.5))
    return torch.where(z < -0.5, lo, torch.where(z > 0.5, hi, z + 0.5 * z * z))


class LangTokenRNN(nn.Module):
    """Dense fixed-state recurrent token reader with n_classes fixed readouts."""

    def __init__(self, width=14, vocab=2, n_classes=2):
        super().__init__()
        assert width >= 2 * n_classes
        self.width = int(width)
        self.vocab = int(vocab)
        self.n_classes = int(n_classes)
        self.W = nn.Parameter(torch.randn(width, width) * 0.15)
        self.E = nn.Parameter(torch.randn(vocab, width) * 0.15)

    def forward(self, tokens):
        B, L = tokens.shape
        h = torch.zeros(B, self.width, dtype=self.W.dtype, device=tokens.device)
        for t in range(L):
            h = phi(h @ self.W.T + self.E[tokens[:, t]])
        logits = torch.stack([(h[:, 2 * c] - h[:, 2 * c + 1]) for c in range(self.n_classes)], dim=1) / math.sqrt(2.0)
        return logits
