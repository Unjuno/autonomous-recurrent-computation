"""Byte-level step-LM with architecture parameterization variants (derived).

Explores parameter-based efficiency: factorized / identity+low-rank transition
operator (the NNT communication form), RMSNorm, residual update, and tied
embedding/head.  Also carries the schedule/HP options so a single runner can
sweep LR, batch and sequence length.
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


def make_activation(name: str):
    name = name.lower()
    if name == "gelu":
        return F.gelu
    if name == "relu2":
        return lambda x: F.relu(x) ** 2
    if name == "swish":
        return F.silu
    raise ValueError(name)


class ArchStepLM(nn.Module):
    def __init__(self, vocab: int, width: int = 512, inner_steps: int = 2, seed: int = 0,
                 feedback: float = 1.0, activation: str = "gelu", init_scale: float = 1.0,
                 param: str = "dense", rank: int = 128, norm: str = "none",
                 norm_place: str = "z", norm_affine: bool = True,
                 residual: bool = False, tie: bool = False):
        super().__init__()
        self.width, self.inner, self.feedback = int(width), int(inner_steps), float(feedback)
        self.param = param
        self.norm_kind = norm
        self.norm_place = norm_place
        self.norm_affine = bool(norm_affine)
        self.residual = bool(residual)
        self.act = make_activation(activation)
        self.emb = nn.Embedding(vocab, width)
        g = torch.Generator().manual_seed(int(seed))
        if param == "dense":
            q, _ = torch.linalg.qr(torch.randn(width, width, generator=g))
            self.W = nn.Parameter(q * float(init_scale))
        elif param in ("lowrank", "identity_lowrank", "bottleneck"):
            r = max(1, min(int(rank), width))
            q, _ = torch.linalg.qr(torch.randn(width, width, generator=g))
            if param in ("lowrank", "bottleneck"):
                U, S, Vt = torch.linalg.svd(q)
                scale = float(init_scale)
                self.A = nn.Parameter(U[:, :r] * scale)
                self.B = nn.Parameter(Vt[:r, :] * scale)
            else:
                U, S, Vt = torch.linalg.svd(q)
                self.a = nn.Parameter(torch.tensor(1.0))
                self.A = nn.Parameter(U[:, :r] * 0.1 * float(init_scale))
                self.B = nn.Parameter(Vt[:r, :] * 0.1 * float(init_scale))
        else:
            raise ValueError(param)
        if norm in ("rms", "layer"):
            self.gamma = nn.Parameter(torch.ones(width)) if norm_affine else None
        self.head = nn.Linear(width, vocab)
        if tie:
            self.head.weight = self.emb.weight
        u = torch.zeros(width)
        u[0] = 1.0
        self.register_buffer("u", u)

    def transition(self):
        if self.param == "dense":
            return self.W
        if self.param in ("lowrank", "bottleneck"):
            return self.A @ self.B
        W = self.a * torch.eye(self.width, device=self.A.device, dtype=self.A.dtype) + self.A @ self.B
        return W

    def _norm(self, x):
        if self.norm_kind == "rms":
            y = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        elif self.norm_kind == "layer":
            mu = x.mean(dim=-1, keepdim=True)
            var = x.var(dim=-1, keepdim=True, unbiased=False)
            y = (x - mu) * torch.rsqrt(var + 1e-5)
        else:
            return x
        if self.norm_affine:
            y = y * self.gamma
        return y

    def forward(self, tokens):
        b, t = tokens.shape
        dev = tokens.device
        h = torch.zeros(b, self.width, device=dev)
        logits = []
        norm_pre = self.norm_place in ("pre", "pre_z")
        norm_z = self.norm_place in ("z", "pre_z", "z_state")
        norm_state = self.norm_place in ("state", "z_state")
        for step_tok in range(t):
            h = h + self.emb(tokens[:, step_tok])
            bit = torch.zeros(b, device=dev)
            for _ in range(self.inner):
                hin = self._norm(h) if norm_pre else h
                if self.param == "dense":
                    z = hin @ self.W.T
                elif self.param == "lowrank":
                    z = (hin @ self.B.T) @ self.A.T
                elif self.param == "identity_lowrank":
                    z = (hin @ self.B.T) @ self.A.T + self.a * hin
                else:  # bottleneck: nonlinear hidden layer in r dims
                    z = self.act(hin @ self.B.T) @ self.A.T
                z = z + self.feedback * bit[:, None] * self.u[None, :]
                if norm_z:
                    z = self._norm(z)
                a = self.act(z)
                h = h + a if self.residual else a
                if norm_state:
                    h = self._norm(h)
                bit = (h[:, 12] - h[:, 13]) / math.sqrt(2.0) if self.width > 13 else h[:, 0]
            logits.append(self.head(h))
        return torch.stack(logits, dim=1)

    def params(self):
        return sum(p.numel() for p in self.parameters())

    def mac_per_token(self):
        # Approximate transition MAC per token (matches earlier arch_sweep_v1 records).
        if self.param == "dense":
            return self.inner * self.width * self.width
        r = self.A.shape[1]
        return self.inner * 2 * self.width * r


def cur_lr_at(step, steps, lr, lr_min, schedule, warmup):
    if warmup > 0 and step < warmup:
        return lr * (step + 1) / warmup
    span = max(1, steps - warmup)
    frac = min(1.0, max(0.0, (step - warmup) / max(1, span - 1)))
    if schedule == "cosine":
        return lr_min + (lr - lr_min) * 0.5 * (1.0 + math.cos(math.pi * frac))
    if schedule == "linear":
        return lr + (lr_min - lr) * frac
    raise ValueError(schedule)


def train_arch(data, steps, device, width=512, inner=2, lr=0.0005, lr_min=0.00005,
               batch=16, seq=64, seed=0, schedule="cosine", warmup=0,
               adamw=False, weight_decay=0.0, activation="gelu", init_scale=1.0,
               feedback=1.0, clip=1.0, param="dense", rank=128, norm="none",
               norm_place="z", norm_affine=True,
               residual=False, tie=False, verbose=True):
    torch.manual_seed(seed)
    model = ArchStepLM(data["vocab"], width=width, inner_steps=inner, seed=seed,
                       feedback=feedback, activation=activation, init_scale=init_scale,
                       param=param, rank=rank, norm=norm, norm_place=norm_place,
                       norm_affine=norm_affine, residual=residual, tie=tie).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay) if adamw else \
          torch.optim.Adam(model.parameters(), lr=lr)
    rng = torch.Generator().manual_seed(seed + 1)
    for step in range(steps):
        clr = cur_lr_at(step, steps, lr, lr_min, schedule, warmup)
        for g in opt.param_groups:
            g["lr"] = clr
        x, y = batched(data["train"], batch, seq, rng, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        if clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        if verbose and ((step + 1) % 500 == 0 or step == 0):
            print(f"arch param={param} r={rank} w={width} norm={norm} res={residual} tie={tie} "
                  f"lr={lr:.2g} step {step + 1}/{steps} ce {float(loss):.4f}", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--inner", type=int, default=2)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.0005)
    ap.add_argument("--lr-min", type=float, default=0.00005)
    ap.add_argument("--schedule", default="cosine")
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--adamw", action="store_true")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--activation", default="gelu")
    ap.add_argument("--init-scale", type=float, default=1.0)
    ap.add_argument("--feedback", type=float, default=1.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--param", default="dense")
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--norm", default="none")
    ap.add_argument("--norm-place", default="z")
    ap.add_argument("--no-norm-affine", dest="norm_affine", action="store_false")
    ap.add_argument("--residual", action="store_true")
    ap.add_argument("--tie", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", type=str, default="")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    t0 = time.time()
    model = train_arch(data, args.steps, device, width=args.width, inner=args.inner,
                       lr=args.lr, lr_min=args.lr_min, batch=args.batch, seq=args.seq,
                       seed=args.seed, schedule=args.schedule, warmup=args.warmup,
                       adamw=args.adamw, weight_decay=args.weight_decay,
                       activation=args.activation, init_scale=args.init_scale,
                       feedback=args.feedback, clip=args.clip, param=args.param,
                       rank=args.rank, norm=args.norm, norm_place=args.norm_place,
                       norm_affine=args.norm_affine, residual=args.residual, tie=args.tie)
    if args.save:
        torch.save(model.state_dict(), args.save)
    va = evaluate(model, data["val"], args.batch, args.seq, device)
    te = evaluate(model, data["test"], args.batch, args.seq, device)
    tag = args.tag or f"arch_{args.param}_r{args.rank}_w{args.width}_{args.steps}"
    rec = {"study": "arc_step_lm_bytes_arch_v1", "tag": tag, "vocab": 256, "width": args.width,
           "inner_steps": args.inner, "steps": args.steps, "seq": args.seq, "batch": args.batch,
           "lr": args.lr, "lr_min": args.lr_min, "schedule": args.schedule, "warmup": args.warmup,
           "optimizer": "adamw" if args.adamw else "adam", "weight_decay": args.weight_decay,
           "activation": args.activation, "init_scale": args.init_scale, "feedback": args.feedback,
           "clip": args.clip, "param": args.param, "rank": args.rank if args.param != "dense" else args.width,
           "norm": args.norm, "norm_place": args.norm_place, "norm_affine": bool(args.norm_affine),
           "residual": bool(args.residual), "tie": bool(args.tie),
           "seed": args.seed, "params": model.params(), "mac_per_token_approx": model.mac_per_token(),
           "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
           "wall_seconds": time.time() - t0, "device": str(device),
           "limits": "Derived architecture (step-LM variants); single seed; short-horizon relative comparison."}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()