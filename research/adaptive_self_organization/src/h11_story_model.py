"""Minimal fixed-state 4-class story-QA classifier and KV-cache Transformer wrapper (H11 story QA)."""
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


class StoryRNN(nn.Module):
    """Fixed-state dense-W recurrent 4-class classifier with fixed pair-difference readout."""
    def __init__(self, width=14, vocab=13, n_classes=4):
        super().__init__()
        if n_classes != 4 or width < 8:
            raise ValueError("StoryRNN needs width>=8 and supports 4 classes")
        self.width, self.vocab, self.n_classes = int(width), int(vocab), int(n_classes)
        self.W = nn.Parameter(torch.randn(width, width) * 0.1)
        self.E = nn.Parameter(torch.randn(vocab, width) * 0.1)

    def forward(self, tokens):
        B, L = tokens.shape
        h = torch.zeros(B, self.width, dtype=self.W.dtype, device=tokens.device)
        for t in range(L):
            h = phi(h @ self.W.T + self.E[tokens[:, t]])
        logits = torch.stack([
            h[:, 0] - h[:, 1],
            h[:, 2] - h[:, 3],
            h[:, 4] - h[:, 5],
            h[:, 6] - h[:, 7],
        ], dim=1) / math.sqrt(2.0)
        return logits


class StoryTransformerClassifier(nn.Module):
    """Minimal 2-layer causal relative-bias Transformer with real incremental KV cache."""
    def __init__(self, vocab=13, out_classes=4, d_model=16, nhead=2, ff=32, nlayers=2, max_rel=8):
        super().__init__()
        from src.h11_assoc_model import CausalTransformerValueLM
        self.net = CausalTransformerValueLM(vocab, out_classes, d_model, nhead, ff, nlayers, max_rel)

    def forward(self, tokens):
        return self.net(tokens)[:, -1, :]

    def forward_cached_logits_and_bytes(self, tokens):
        logits, bytes_total = self.net.forward_cached_logits_and_bytes(tokens)
        return logits[:, -1, :], bytes_total
