"""Vocabulary-4 fixed-state token-I/O prototype with 4 fixed readouts."""
from __future__ import annotations
import math
import torch
import torch.nn as nn


def phi(z):
    lo_z = torch.minimum(z, torch.full_like(z, -0.5)); hi_z = torch.maximum(z, torch.full_like(z, 0.5))
    lo = -1.0 + 0.625 / (1.0 + 0.8 * (-0.5 - lo_z)); hi = 1.0 - 0.375 / (1.0 + 4.0 * (hi_z - 0.5))
    return torch.where(z < -0.5, lo, torch.where(z > 0.5, hi, z + 0.5 * z * z))


class VocabRNN(nn.Module):
    def __init__(self, width=14, vocab=4):
        super().__init__()
        self.W = nn.Parameter(torch.randn(width, width) * 0.15)
        self.E = nn.Parameter(torch.randn(vocab, width) * 0.15)

    def forward(self, tokens):
        B, L = tokens.shape
        h = torch.zeros(B, 14, dtype=self.W.dtype, device=tokens.device)
        for t in range(L):
            h = phi(h @ self.W.T + self.E[tokens[:, t]])
        logits = torch.stack([(h[:, 0] - h[:, 1]), (h[:, 2] - h[:, 3]),
                              (h[:, 4] - h[:, 5]), (h[:, 6] - h[:, 7])], dim=1) / math.sqrt(2.0)
        return logits
