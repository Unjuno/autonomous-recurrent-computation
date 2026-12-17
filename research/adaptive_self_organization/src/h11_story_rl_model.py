"""Transformer story-QA classifier with value head for RL policy optimization."""
from __future__ import annotations
import torch
import torch.nn as nn
from src.h11_assoc_model import CausalTransformerValueLM


class StoryTransformerRL(CausalTransformerValueLM):
    def __init__(self, vocab=13, out_classes=4, d_model=16, nhead=2, ff=32, nlayers=2, max_rel=8):
        super().__init__(vocab, out_classes, d_model, nhead, ff, nlayers, max_rel)
        self.value_head = nn.Linear(d_model, 1)

    def forward_hidden(self, tokens):
        x = self.emb(tokens)
        for block in self.blocks:
            x = block(x)
        return self.ln_f(x)[:, -1, :]

    def forward_both(self, tokens):
        h = self.forward_hidden(tokens)
        return self.head(h), self.value_head(h).squeeze(-1)

    def forward(self, tokens):
        logits, _ = self.forward_both(tokens)
        return logits
