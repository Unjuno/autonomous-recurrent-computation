"""Minimal causal Transformer LM with relative-position bias and real incremental KV cache."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RelCausalBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, ff: int, max_rel: int = 8):
        super().__init__()
        self.d_model, self.nhead, self.max_rel = d_model, nhead, max_rel
        self.dh = d_model // nhead
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ff)
        self.fc2 = nn.Linear(ff, d_model)
        self.rel_bias = nn.Parameter(torch.zeros(max_rel))

    def forward(self, x):
        B, L, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.nhead, self.dh).transpose(1, 2)
        k = k.view(B, L, self.nhead, self.dh).transpose(1, 2)
        v = v.view(B, L, self.nhead, self.dh).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dh)
        pos = torch.arange(L, device=x.device)
        dist = pos[:, None] - pos[None, :]
        idx = torch.clamp(dist, 0, self.max_rel - 1)
        scores = scores + self.rel_bias[idx].view(1, 1, L, L)
        mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), 1)
        scores = scores.masked_fill(mask.view(1, 1, L, L), float("-inf"))
        att = torch.softmax(scores, dim=-1)
        out = torch.matmul(att, v).transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.proj(out)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x

    def step(self, x, k_cache=None, v_cache=None):
        # x: (B,D) one new token; cache: (B,nhead,t,dh)
        B, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, self.nhead, 1, self.dh)
        k = k.view(B, self.nhead, 1, self.dh)
        v = v.view(B, self.nhead, 1, self.dh)
        if k_cache is None:
            k_cache, v_cache = k, v
        else:
            k_cache = torch.cat([k_cache, k], dim=2)
            v_cache = torch.cat([v_cache, v], dim=2)
        t_len = k_cache.shape[2]
        scores = torch.matmul(q, k_cache.transpose(-2, -1)) / math.sqrt(self.dh)
        dist = (t_len - 1) - torch.arange(t_len, device=x.device)
        idx = torch.clamp(dist, 0, self.max_rel - 1)
        scores = scores + self.rel_bias[idx].view(1, 1, 1, t_len)
        att = torch.softmax(scores, dim=-1)
        out = torch.matmul(att, v_cache).transpose(1, 2).contiguous().view(B, D)
        x = x + self.proj(out)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x, k_cache, v_cache


class CausalTransformerLM(nn.Module):
    def __init__(self, vocab=4, d_model=16, nhead=2, ff=32, nlayers=2, max_rel=8):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList([RelCausalBlock(d_model, nhead, ff, max_rel) for _ in range(nlayers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab)

    def forward(self, tokens):
        x = self.emb(tokens)
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))

    def forward_cached_logits_and_bytes(self, tokens):
        # incremental real KV cache; returns logits (B,L,vocab) and total cache bytes
        B, L = tokens.shape
        caches = [None] * len(self.blocks)
        logits = []
        for t in range(L):
            x = self.emb(tokens[:, t])
            new_caches = []
            for li, block in enumerate(self.blocks):
                k_cache, v_cache = caches[li] if caches[li] is not None else (None, None)
                x, k_cache, v_cache = block.step(x, k_cache, v_cache)
                new_caches.append((k_cache, v_cache))
            caches = new_caches
            logits.append(self.head(self.ln_f(x)))
        total_bytes = int(sum((k.numel() + v.numel()) * k.element_size() for k, v in caches))
        return torch.stack(logits, dim=1), total_bytes
