"""Minimal fixed-state binary token/grammar classifier (H11 grammar prototype)."""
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


class BinaryTokenRNN(nn.Module):
    def __init__(self, width=14, vocab=7, n_classes=2):
        super().__init__()
        self.width, self.vocab, self.n_classes = int(width), int(vocab), int(n_classes)
        self.W = nn.Parameter(torch.randn(width, width) * 0.1)
        self.E = nn.Parameter(torch.randn(vocab, width) * 0.1)

    def forward(self, tokens):
        B, L = tokens.shape
        h = torch.zeros(B, self.width, dtype=self.W.dtype, device=tokens.device)
        for t in range(L):
            h = phi(h @ self.W.T + self.E[tokens[:, t]])
        return torch.stack([(h[:, 0] - h[:, 1]), (h[:, 2] - h[:, 3])], dim=1) / math.sqrt(2.0)


class GrammarTransformerClassifier(nn.Module):
    def __init__(self, vocab=7, out_classes=2, d_model=16, nhead=2, ff=32, nlayers=2, max_rel=8):
        super().__init__()
        from src.h11_assoc_model import CausalTransformerValueLM
        self.net = CausalTransformerValueLM(vocab, out_classes, d_model, nhead, ff, nlayers, max_rel)

    def forward(self, tokens):
        return self.net(tokens)[:, -1, :]

    def forward_cached_logits_and_bytes(self, tokens):
        logits, bytes_total = self.net.forward_cached_logits_and_bytes(tokens)
        return logits[:, -1, :], bytes_total
