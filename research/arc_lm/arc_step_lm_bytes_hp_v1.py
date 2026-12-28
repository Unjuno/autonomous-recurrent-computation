"""Byte-level step-loop LM with configurable hyperparameters (derived architecture).

Extends arc_step_lm_bytes_cosine_v1.py with exploration axes that were previously
fixed:
  --schedule {cosine,linear,invsqrt,onecycle}
  --warmup N
  --weight-decay, --adamw
  --activation {gelu,relu2,swish,tanh}
  --init-scale (scales the orthogonal W initialization)
  --feedback, --clip

Used for hyperparameter exploration on the existing byte-level step-LM.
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
    if name == "tanh":
        return torch.tanh
    raise ValueError(f"unknown activation {name}")


class StepLMHP(nn.Module):
    def __init__(self, vocab: int, width: int = 64, inner_steps: int = 10, seed: int = 0,
                 feedback: float = 1.0, activation: str = "gelu", init_scale: float = 1.0):
        super().__init__()
        self.width, self.inner, self.feedback = int(width), int(inner_steps), float(feedback)
        self.act = make_activation(activation)
        self.emb = nn.Embedding(vocab, width)
        g = torch.Generator().manual_seed(int(seed))
        q, _ = torch.linalg.qr(torch.randn(width, width, generator=g))
        self.W = nn.Parameter(q * float(init_scale))
        self.head = nn.Linear(width, vocab)
        u = torch.zeros(width)
        u[0] = 1.0
        self.register_buffer("u", u)

    def forward(self, tokens):
        b, t = tokens.shape
        h = torch.zeros(b, self.width, device=tokens.device)
        logits, bits_out = [], []
        for step_tok in range(t):
            h = h + self.emb(tokens[:, step_tok])
            bit = torch.zeros(b, device=tokens.device)
            bits = []
            for _ in range(self.inner):
                z = h @ self.W.T + self.feedback * bit[:, None] * self.u[None, :]
                h = self.act(z)
                bit = (h[:, 12] - h[:, 13]) / math.sqrt(2.0) if self.width > 13 else h[:, 0]
                bits.append(bit)
            bits_out.append(torch.stack(bits, dim=1))
            logits.append(self.head(h))
        return torch.stack(logits, dim=1)

    def params(self):
        return sum(p.numel() for p in self.parameters())


def cur_lr_at(step, steps, lr, lr_min, schedule, warmup):
    if warmup > 0 and step < warmup:
        return lr * (step + 1) / warmup
    span = max(1, steps - warmup)
    frac = min(1.0, max(0.0, (step - warmup) / max(1, span - 1)))
    if schedule == "cosine":
        return lr_min + (lr - lr_min) * 0.5 * (1.0 + math.cos(math.pi * frac))
    if schedule == "linear":
        return lr + (lr_min - lr) * frac
    if schedule == "invsqrt":
        floor = 2.0 ** -0.5
        shape = ((1.0 + frac) ** -0.5 - floor) / (1.0 - floor)
        return lr_min + (lr - lr_min) * shape
    if schedule == "onecycle":
        if frac < 0.5:
            return lr_min + (lr - lr_min) * (frac / 0.5)
        f2 = (frac - 0.5) / 0.5
        return lr_min + (lr - lr_min) * 0.5 * (1.0 + math.cos(math.pi * f2))
    raise ValueError(schedule)


def train_hp(data, steps, device, width, inner, lr, lr_min, batch, seq, seed, schedule="cosine",
             warmup=0, adamw=False, weight_decay=0.01, activation="gelu", init_scale=1.0,
             feedback=1.0, clip=1.0, verbose=True):
    torch.manual_seed(seed)
    model = StepLMHP(data["vocab"], width=width, inner_steps=inner, seed=seed,
                     feedback=feedback, activation=activation, init_scale=init_scale).to(device)
    if adamw:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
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
            print(f"hp w={width} sch={schedule} wu={warmup} wd={weight_decay} act={activation} "
                  f"init={init_scale} step {step + 1}/{steps} lr {clr:.3g} ce {float(loss):.4f}", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--inner", type=int, default=2)
    ap.add_argument("--steps", type=int, default=3000)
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
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="enwik8_20m.txt")
    ap.add_argument("--tag", default="")
    ap.add_argument("--save", type=str, default="")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / args.data)
    t0 = time.time()
    model = train_hp(data, args.steps, device, args.width, args.inner, args.lr, args.lr_min,
                     args.batch, args.seq, args.seed, schedule=args.schedule, warmup=args.warmup,
                     adamw=args.adamw, weight_decay=args.weight_decay, activation=args.activation,
                     init_scale=args.init_scale, feedback=args.feedback, clip=args.clip)
    if args.save:
        torch.save(model.state_dict(), args.save)
    va = evaluate(model, data["val"], args.batch, args.seq, device)
    te = evaluate(model, data["test"], args.batch, args.seq, device)
    tag = args.tag or f"stepLM_bytes_hp_w{args.width}_{args.schedule}_wu{args.warmup}_wd{args.weight_decay}_{args.activation}_is{args.init_scale}_{args.steps}"
    rec = {"study": "arc_step_lm_bytes_hp_v1", "tag": tag, "vocab": 256, "data": args.data,
           "width": args.width, "inner_steps": args.inner, "steps": args.steps, "seq": args.seq,
           "batch": args.batch, "lr": args.lr, "lr_min": args.lr_min, "schedule": args.schedule,
           "warmup": args.warmup, "optimizer": "adamw" if args.adamw else "adam",
           "weight_decay": args.weight_decay if args.adamw else 0.0,
           "activation": args.activation, "init_scale": args.init_scale, "feedback": args.feedback,
           "clip": args.clip, "seed": args.seed, "params": model.params(),
           "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
           "wall_seconds": time.time() - t0, "device": str(device),
           "limits": "Derived architecture (step-LM); hyperparameter exploration arm; single seed; short-horizon relative comparison."}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()