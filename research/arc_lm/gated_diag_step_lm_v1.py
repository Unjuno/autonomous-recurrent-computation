"""Gated diagonal recurrent byte step-LM (derived; StateHead/Reverb-inspired).

Per token:
  x_t = emb_bottleneck(token)          (rank e_in)
  a_t = sigmoid(W_a x_t + b_a)         (retention gate, bias init ~0.88)
  c_t = tanh(W_c x_t + b_c)            (candidate)
  h_t = a_t * h_{t-1} + (1 - a_t) * c_t
  y_t = h_t * sigmoid(W_o x_t + b_o)   (optional output gate)
  logits_t = head(rmsnorm(y_t) if rms_y else y_t)
Fixed-size state D floats, no KV cache, no positional embeddings.
Derived architecture only; NOT Original ARC.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedDiagStepLM(nn.Module):
    def __init__(self, vocab: int = 256, D: int = 768, e_in: int = 32,
                 out_gate: bool = True, rms_y: bool = False,
                 gate_bias: float = 2.0, head_bias: bool = True, seed: int = 0):
        super().__init__()
        self.D = int(D)
        self.e_in = int(e_in)
        self.out_gate = bool(out_gate)
        self.rms_y = bool(rms_y)
        self.head_bias = bool(head_bias)
        g = torch.Generator().manual_seed(int(seed))
        self.emb = nn.Embedding(vocab, self.e_in)
        self.gate_a = nn.Linear(self.e_in, self.D, bias=True)
        self.cand = nn.Linear(self.e_in, self.D, bias=True)
        if self.out_gate:
            self.gate_o = nn.Linear(self.e_in, self.D, bias=True)
        if self.rms_y:
            self.gamma = nn.Parameter(torch.ones(self.D))
        self.head = nn.Linear(self.D, vocab, bias=self.head_bias)
        with torch.no_grad():
            self.gate_a.bias.fill_(gate_bias)
            self.gate_o_bias_init = None
        # Dummy generator use to keep signature aligned with other models (no effect)
        _ = torch.randn(1, generator=g)

    def params(self):
        p = 256 * self.e_in  # embedding
        # gate_a weight+bias, cand weight+bias
        p += self.e_in * self.D + self.D + self.e_in * self.D + self.D
        if self.out_gate:
            p += self.e_in * self.D + self.D
        if self.rms_y:
            p += self.D
        p += self.D * 256 + (256 if self.head_bias else 0)
        return p

    def mac_per_token(self):
        mac = 0
        mac += 2 * self.e_in * self.D  # gate_a + cand
        if self.out_gate:
            mac += self.e_in * self.D
        mac += self.D * 256  # head
        return mac

    def forward(self, tokens):
        b, t = tokens.shape
        dev = tokens.device
        h = torch.zeros(b, self.D, device=dev)
        logits = []
        for step in range(t):
            x = self.emb(tokens[:, step])
            a = torch.sigmoid(self.gate_a(x))
            c = torch.tanh(self.cand(x))
            h = a * h + (1.0 - a) * c
            y = h * torch.sigmoid(self.gate_o(x)) if self.out_gate else h
            if self.rms_y:
                y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.gamma
            logits.append(self.head(y))
        return torch.stack(logits, dim=1)
