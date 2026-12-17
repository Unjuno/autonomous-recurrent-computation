"""Two-hop chain-of-thought Transformer wrapper for H11/R14/R15 COT-RL v1."""
from __future__ import annotations
import torch
import torch.nn as nn
from src.h11_assoc_model import CausalTransformerValueLM


class TwoHopCoTTransformer(nn.Module):
    """Minimal causal Transformer whose last-token 8-way head splits mid/final entity logits."""

    def __init__(self, vocab=10, d_model=16, nhead=2, ff=32, nlayers=2, max_rel=8, out_classes=8):
        super().__init__()
        self.net = CausalTransformerValueLM(vocab, out_classes, d_model, nhead, ff, nlayers, max_rel)

    def forward_last(self, tokens):
        logits = self.net(tokens)
        return logits[:, -1, :]
