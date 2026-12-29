"""Dense step-LM with a small set of untied/cycled dense transition matrices.

Derived architecture:
  full untied embedding/head, RMSNorm on preactivation, GELU, feedback bit.
  inner steps cycle through n_mats independent dense D x D matrices:
      W_0, W_1, ..., W_{n_mats-1}, W_0, ...
  This spends the parameter budget on matrix diversity as well as recurrence
  depth: e.g. D273 inner3 pair (2 dense matrices) fills both params and MAC,
  D240 inner4 triple (3 dense matrices) fills params, D325 inner2 tied is the
  earlier best control (1 matrix reused twice).

Derived architecture only; NOT Original ARC.
"""
from __future__ import annotations
import argparse
import json
import math
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from arc_lm_v1 import batched, bpc, evaluate  # noqa: E402
from arc_step_lm_bytes_v1 import load_bytes  # noqa: E402

RESULTS = HERE / "results"


class MultiMatrixStepLM(nn.Module):
    def __init__(self, vocab: int, D: int = 273, n_mats: int = 2, inner_steps: int = 3,
                 norm: str = "rms", seed: int = 0, feedback: float = 1.0,
                 activation: str = "gelu", e: int = 0, head_nonlin: bool = False,
                 tie_io: bool = False, residual: bool = False,
                 emb_scale: float = 1.0, cycle_continuous: bool = False,
                 e_in: int = 0, z_bias: bool = False, post_bias: bool = False,
                 step_gamma: bool = False, residual_mix: float = 0.0,
                 w_init: str = "orth", gate_mode: str = "none",
                 gate_init: float = 0.95, fb_k: int = 1,
                 inject_each_inner: bool = False,
                 readout_tok_skip: float = 0.0,
                 readout_tok_skip_learnable: bool = False,
                 norm_pos: str = "z", preact_residual: float = 0.0,
                 n_mats_override=None):
        super().__init__()
        self.D, self.inner, self.n_mats = int(D), int(inner_steps), int(n_mats)
        self.feedback = float(feedback)
        self.norm_kind = norm
        self.e = int(e)
        self.bottleneck_head = bool(self.e and self.e < self.D)
        self.head_nonlin = bool(head_nonlin)
        self.tie_io = bool(tie_io and not self.bottleneck_head)
        self.residual = bool(residual)
        self.emb_scale = float(emb_scale)
        self.cycle_continuous = bool(cycle_continuous)
        self.e_in = int(e_in) if 0 < int(e_in) < self.D else 0
        self.z_bias = bool(z_bias)
        self.post_bias = bool(post_bias)
        self.step_gamma = bool(step_gamma)
        self.residual_mix = float(residual_mix)
        self.w_init = w_init
        self.gate_mode = gate_mode
        self.gate_init = float(gate_init)
        self.fb_k = int(fb_k)
        self.inject_each_inner = bool(inject_each_inner)
        self.readout_tok_skip = float(readout_tok_skip)
        self.readout_tok_skip_learnable = bool(readout_tok_skip_learnable)
        self.norm_pos = norm_pos
        self.preact_residual = float(preact_residual)
        if self.fb_k < 1 or self.D < 12 + 2 * self.fb_k:
            raise ValueError("invalid fb_k")
        if activation == "gelu":
            self.act = F.gelu
        elif activation == "swish":
            self.act = F.silu
        elif activation == "relu2":
            self.act = lambda x: F.relu(x).pow(2)
        else:
            raise ValueError(activation)
        g = torch.Generator().manual_seed(int(seed))
        if self.e_in:
            self.emb = nn.Embedding(vocab, self.e_in)
            self.inp = nn.Linear(self.e_in, self.D, bias=False)
        else:
            self.emb = nn.Embedding(vocab, self.D)
        if self.bottleneck_head:
            self.head_down = nn.Linear(self.D, self.e, bias=False)
            self.head_out = nn.Linear(self.e, vocab)
        else:
            self.head = nn.Linear(self.D, vocab)
            if self.tie_io:
                self.head.weight = self.emb.weight
        # independent dense transitions (orthogonal or Gaussian init)
        mats = []
        for _ in range(self.n_mats):
            if self.w_init == "orth":
                q, _ = torch.linalg.qr(torch.randn(self.D, self.D, generator=g))
            elif self.w_init == "gauss":
                q = torch.randn(self.D, self.D, generator=g) / math.sqrt(self.D)
            else:
                raise ValueError(self.w_init)
            mats.append(q)
        self.W = nn.Parameter(torch.stack(mats, 0))  # (n_mats, D, D)
        if norm in ("rms", "layer"):
            if self.step_gamma:
                self.gamma = nn.Parameter(torch.ones(self.inner, self.D))
            else:
                self.gamma = nn.Parameter(torch.ones(self.D))
        if self.z_bias:
            self.zb = nn.Parameter(torch.zeros(self.D))
        if self.post_bias:
            self.pb = nn.Parameter(torch.zeros(self.D))
        if self.gate_mode != "none":
            gi = min(max(self.gate_init, 1e-4), 1 - 1e-4)
            b0 = math.log(gi / (1.0 - gi))
            self.gate_b = nn.Parameter(torch.full((self.D,), b0))
            if self.gate_mode in ("h", "a"):
                self.gate_v = nn.Parameter(torch.zeros(self.D))
            elif self.gate_mode != "static":
                raise ValueError(self.gate_mode)
        if self.readout_tok_skip_learnable:
            self.readout_skip = nn.Parameter(torch.tensor(self.readout_tok_skip))
        u = torch.zeros(self.D)
        u[0] = 1.0
        self.register_buffer("u", u)

    def params(self):
        # W (M*D^2) + embedding (256*D or 256*e_in + e_in*D) + norm/bias + head
        emb_p = (256 * self.e_in + self.e_in * self.D) if self.e_in else 256 * self.D
        base = self.n_mats * self.D * self.D + emb_p
        if self.norm_kind in ("rms", "layer"):
            base += self.D * (self.inner if self.step_gamma else 1)
        if self.z_bias:
            base += self.D
        if self.post_bias:
            base += self.D
        if self.gate_mode != "none":
            base += self.D * (2 if self.gate_mode in ("h", "a") else 1)
        if self.readout_tok_skip_learnable:
            base += 1
        if self.bottleneck_head:
            base += self.D * self.e + 256 * self.e + 256
        elif self.tie_io:
            base += 256
        else:
            base += 256 * self.D + 256
        return base

    def mac_per_token(self):
        head_mac = (self.D * self.e + 256 * self.e) if self.bottleneck_head else 256 * self.D
        in_mac = self.D * self.e_in if self.e_in else 0
        return self.inner * self.D * self.D + in_mac + head_mac

    def forward(self, tokens):
        b, t = tokens.shape
        dev = tokens.device
        h = torch.zeros(b, self.D, device=dev, dtype=self.W.dtype)
        logits = []
        for step_tok in range(t):
            if self.e_in:
                tok_add = self.emb_scale * self.inp(self.emb(tokens[:, step_tok]))
            else:
                tok_add = self.emb_scale * self.emb(tokens[:, step_tok])
            if not self.inject_each_inner:
                h = h + tok_add
            fb_vec = torch.zeros(b, self.D, device=dev, dtype=self.W.dtype)
            phase = step_tok * self.inner if self.cycle_continuous else 0
            for i in range(self.inner):
                if self.inject_each_inner:
                    h = h + tok_add
                prev_h = h
                Wi = self.W[(phase + i) % self.n_mats]
                if self.norm_kind in ("rms", "layer"):
                    gamma_i = self.gamma[i] if self.step_gamma else self.gamma
                if self.norm_pos == "pre":
                    if self.norm_kind == "rms":
                        hn = prev_h * torch.rsqrt(prev_h.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * gamma_i
                    elif self.norm_kind == "layer":
                        mu = prev_h.mean(dim=-1, keepdim=True)
                        var = prev_h.var(dim=-1, keepdim=True, unbiased=False)
                        hn = (prev_h - mu) * torch.rsqrt(var + 1e-5) * gamma_i
                    else:
                        hn = prev_h
                    z = hn @ Wi.T
                    if self.preact_residual != 0.0:
                        z = z + self.preact_residual * prev_h
                    z = z + self.feedback * fb_vec
                    if self.z_bias:
                        z = z + self.zb
                    if self.post_bias:
                        z = z + self.pb
                else:
                    z = h @ Wi.T
                    if self.preact_residual != 0.0:
                        z = z + self.preact_residual * prev_h
                    z = z + self.feedback * fb_vec
                    if self.z_bias:
                        z = z + self.zb
                    if self.norm_kind == "rms":
                        z = z * torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * gamma_i
                    elif self.norm_kind == "layer":
                        mu = z.mean(dim=-1, keepdim=True)
                        var = z.var(dim=-1, keepdim=True, unbiased=False)
                        z = (z - mu) * torch.rsqrt(var + 1e-5) * gamma_i
                    if self.post_bias:
                        z = z + self.pb
                a = self.act(z)
                if self.residual:
                    h = h + a
                elif self.gate_mode != "none":
                    if self.gate_mode == "static":
                        gate = torch.sigmoid(self.gate_b)
                    elif self.gate_mode == "h":
                        gate = torch.sigmoid(prev_h * self.gate_v + self.gate_b)
                    else:
                        gate = torch.sigmoid(a * self.gate_v + self.gate_b)
                    h = gate * a + (1.0 - gate) * prev_h
                elif self.residual_mix != 0.0:
                    h = a + self.residual_mix * prev_h
                else:
                    h = a
                if self.D > 13:
                    bits = (h[:, 12:12 + 2 * self.fb_k:2]
                            - h[:, 13:13 + 2 * self.fb_k:2]) / math.sqrt(2.0)
                else:
                    bits = h[:, :self.fb_k]
                fb_vec = torch.zeros(b, self.D, device=dev, dtype=self.W.dtype)
                fb_vec[:, :self.fb_k] = bits
            if self.readout_tok_skip_learnable or self.readout_tok_skip != 0.0:
                skip_val = self.readout_skip if self.readout_tok_skip_learnable else self.readout_tok_skip
                h_read = h + skip_val * tok_add
            else:
                h_read = h
            if self.bottleneck_head:
                y = self.head_down(h_read)
                if self.head_nonlin:
                    y = self.act(y)
                logits.append(self.head_out(y))
            else:
                logits.append(self.head(h_read))
        return torch.stack(logits, dim=1)


def train_multi(data, steps, device, D=273, n_mats=2, inner=3, norm="rms",
                lr=0.0005, lr_min=0.00005, batch=16, seq=64, seed=0,
                feedback=1.0, activation="gelu", clip=1.0, verbose=True):
    torch.manual_seed(seed)
    model = MultiMatrixStepLM(data["vocab"], D=D, n_mats=n_mats, inner_steps=inner,
                              norm=norm, seed=seed, feedback=feedback,
                              activation=activation).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = torch.Generator().manual_seed(seed + 1)
    for step in range(steps):
        frac = step / max(1, steps - 1)
        cur_lr = lr_min + (lr - lr_min) * 0.5 * (1.0 + math.cos(math.pi * frac))
        for gp in opt.param_groups:
            gp["lr"] = cur_lr
        x, y = batched(data["train"], batch, seq, rng, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        if clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        if verbose and ((step + 1) % 500 == 0 or step == 0):
            print(f"mm D={D} mats={n_mats} in={inner} norm={norm} "
                  f"step {step + 1}/{steps} ce {float(loss):.4f}", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--D", type=int, default=273)
    ap.add_argument("--mats", type=int, default=2)
    ap.add_argument("--inner", type=int, default=3)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.0005)
    ap.add_argument("--lr-min", type=float, default=0.00005)
    ap.add_argument("--norm", default="rms")
    ap.add_argument("--activation", default="gelu")
    ap.add_argument("--feedback", type=float, default=1.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    t0 = time.time()
    model = train_multi(data, args.steps, device, D=args.D, n_mats=args.mats,
                        inner=args.inner, norm=args.norm, lr=args.lr,
                        lr_min=args.lr_min, batch=args.batch, seq=args.seq,
                        seed=args.seed, feedback=args.feedback,
                        activation=args.activation, clip=args.clip)
    va = evaluate(model, data["val"], args.batch, args.seq, device)
    te = evaluate(model, data["test"], args.batch, args.seq, device)
    tag = args.tag or f"mm_step_lm_v1_D{args.D}_m{args.mats}_in{args.inner}_{args.norm}_{args.steps}"
    rec = {"study": "multi_matrix_step_lm_v1", "tag": tag, "vocab": 256,
           "D": args.D, "n_mats": args.mats, "inner_steps": args.inner,
           "norm": args.norm, "activation": args.activation, "feedback": args.feedback,
           "clip": args.clip, "steps": args.steps, "seq": args.seq, "batch": args.batch,
           "lr": args.lr, "lr_min": args.lr_min, "seed": args.seed,
           "params": model.params(), "mac_per_token_approx": model.mac_per_token(),
           "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
           "wall_seconds": time.time() - t0, "device": str(device),
           "limits": "Derived architecture (dense transition cycle of n_mats independent matrices, full untied I/O); NOT Original ARC; single seed; short-horizon comparison."}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()
