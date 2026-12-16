"""Token-vocab21 causal Transformer with 4-class value readout for H11 associative recall."""
from __future__ import annotations
import torch.nn as nn
from src.h11_kv_transformer_model import CausalTransformerLM


class CausalTransformerValueLM(CausalTransformerLM):
    def __init__(self, vocab=21, out_classes=4, d_model=16, nhead=2, ff=32, nlayers=2, max_rel=8):
        super().__init__(vocab, d_model, nhead, ff, nlayers, max_rel)
        self.head = nn.Linear(d_model, out_classes)
