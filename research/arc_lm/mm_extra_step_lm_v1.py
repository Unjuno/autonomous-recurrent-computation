"""Extended dense multi-matrix step-LM variants (Wave 29 architecture levers).

Derived architecture experiments; NOT Original ARC.
Same backbone as K2/K3 dense multi-matrix (input bottleneck e_in, RMSNorm on
preactivation z, GELU, 1-bit feedback, untied head) with optional:
- activation: gelu / tanh / sigmoid / silu
- w_mode: free / sym / skew / row_norm / circulant
- fb_mode: fixed (h[12]-h[13]) / learned (learned readout vector initialized to base)
- conv_k: causal depthwise conv (kernel k) over bottleneck embeddings before inp
- cond_r: token-dependent rank-r perturbation of the transition:
    z += s_i(x) * (U (V h)),  s_i(x) = x . p_i, shared U (D,r), V (r,D), p (M,e)
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ExtraMMStepLM(nn.Module):
    def __init__(self, vocab: int = 256, D: int = 315, n_mats: int = 2,
                 inner_steps: int = 2, e_in: int = 32, feedback: float = 1.0,
                 activation: str = "gelu", w_mode: str = "free",
                 fb_mode: str = "fixed", conv_k: int = 0, cond_r: int = 0,
                 seed: int = 0):
        super().__init__()
        self.vocab, self.D, self.n_mats, self.inner = vocab, int(D), int(n_mats), int(inner_steps)
        self.e_in = int(e_in)
        self.feedback = float(feedback)
        self.activation = activation
        self.w_mode = w_mode
        self.fb_mode = fb_mode
        self.conv_k = int(conv_k)
        self.cond_r = int(cond_r)
        if activation == "gelu":
            self.act = F.gelu
        elif activation == "tanh":
            self.act = torch.tanh
        elif activation == "sigmoid":
            self.act = torch.sigmoid
        elif activation == "silu":
            self.act = F.silu
        else:
            raise ValueError(activation)
        g = torch.Generator().manual_seed(int(seed))
        self.emb = nn.Embedding(vocab, self.e_in)
        self.inp = nn.Linear(self.e_in, self.D, bias=False)
        if w_mode in ("free", "sym", "skew", "row_norm"):
            mats = []
            for _ in range(self.n_mats):
                q, _ = torch.linalg.qr(torch.randn(self.D, self.D, generator=g))
                mats.append(q)
            self.W_raw = nn.Parameter(torch.stack(mats, 0))
        elif w_mode == "circulant":
            c = torch.randn(self.n_mats, self.D, generator=g) / math.sqrt(self.D)
            with torch.no_grad():
                spec = torch.fft.fft(c, dim=-1).abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
                c = c / spec
            self.c = nn.Parameter(c)
            idx = (torch.arange(self.D)[:, None] - torch.arange(self.D)[None, :]) % self.D
            self.register_buffer("cidx", idx)
        else:
            raise ValueError(w_mode)
        if self.fb_mode == "learned":
            w = torch.zeros(self.D)
            w[12] = 1.0 / math.sqrt(2.0)
            w[13] = -1.0 / math.sqrt(2.0)
            self.fb_w = nn.Parameter(w)
        elif self.fb_mode != "fixed":
            raise ValueError(fb_mode)
        self.gamma = nn.Parameter(torch.ones(self.D))
        self.head = nn.Linear(self.D, vocab, bias=True)
        if self.conv_k > 1:
            cw = torch.zeros(self.e_in, 1, self.conv_k)
            cw[:, 0, self.conv_k - 1] = 1.0  # lag 0 identity at init
            self.conv_w = nn.Parameter(cw)
        if self.cond_r > 0:
            self.cond_U = nn.Parameter(torch.randn(self.D, self.cond_r, generator=g) / math.sqrt(self.D))
            self.cond_V = nn.Parameter(torch.randn(self.cond_r, self.D, generator=g) / math.sqrt(self.D))
            self.cond_p = nn.Parameter(torch.zeros(self.n_mats, self.e_in))

    def params(self):
        p = 256 * self.e_in + self.e_in * self.D
        if self.w_mode == "circulant":
            p += self.n_mats * self.D
        else:
            p += self.n_mats * self.D * self.D
        p += self.D  # gamma
        if self.fb_mode == "learned":
            p += self.D
        p += self.D * 256 + 256
        if self.conv_k > 1:
            p += self.e_in * self.conv_k
        if self.cond_r > 0:
            p += 2 * self.D * self.cond_r + self.n_mats * self.e_in
        return p

    def mac_per_token(self):
        mac = self.inner * self.D * self.D + self.D * self.e_in + self.D * 256
        if self.fb_mode == "learned":
            mac += self.inner * self.D
        if self.conv_k > 1:
            mac += self.e_in * (self.conv_k - 1)
        if self.cond_r > 0:
            mac += self.inner * (self.e_in + 2 * self.D * self.cond_r)
        return mac

    def _get_W(self):
        if self.w_mode == "free":
            return [self.W_raw[m] for m in range(self.n_mats)]
        if self.w_mode == "sym":
            return [(self.W_raw[m] + self.W_raw[m].t()) * 0.7071067811865476
                    for m in range(self.n_mats)]
        if self.w_mode == "skew":
            return [(self.W_raw[m] - self.W_raw[m].t()) * 0.7071067811865476
                    for m in range(self.n_mats)]
        if self.w_mode == "row_norm":
            return [self.W_raw[m] / self.W_raw[m].norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    for m in range(self.n_mats)]
        if self.w_mode == "circulant":
            return [self.c[m][self.cidx] for m in range(self.n_mats)]
        raise ValueError(self.w_mode)

    def forward(self, tokens):
        b, t = tokens.shape
        dev = tokens.device
        x = self.emb(tokens)  # (B,T,e)
        if self.conv_k > 1:
            xt = x.transpose(1, 2)
            xp = F.pad(xt, (self.conv_k - 1, 0))
            x = F.conv1d(xp, self.conv_w, groups=self.e_in).transpose(1, 2)
        tok_adds = self.inp(x)  # (B,T,D)
        Ws = self._get_W()
        h = torch.zeros(b, self.D, device=dev)
        logits = []
        for step_t in range(t):
            h = h + tok_adds[:, step_t]
            fb_vec = torch.zeros(b, self.D, device=dev)
            x_t = x[:, step_t]  # (B,e)
            for i in range(self.inner):
                m = i % self.n_mats
                z = h @ Ws[m].t()
                if self.cond_r > 0:
                    s = (x_t * self.cond_p[m]).sum(dim=-1, keepdim=True)
                    mod = (h @ self.cond_V.t()) @ self.cond_U.t()
                    z = z + s * mod
                z = z + self.feedback * fb_vec
                z = z * torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.gamma
                h = self.act(z)
                if self.fb_mode == "learned":
                    bit = (h @ self.fb_w).unsqueeze(-1)
                else:
                    bit = (h[:, 12:13] - h[:, 13:14]) * 0.7071067811865476
                fb_vec = torch.zeros(b, self.D, device=dev)
                fb_vec[:, :1] = bit
            logits.append(self.head(h))
        return torch.stack(logits, dim=1)
