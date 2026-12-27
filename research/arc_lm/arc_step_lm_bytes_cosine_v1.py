"""Byte-level step-loop LM with cosine learning-rate decay (derived architecture).

Same ARCStepLM as arc_step_lm_bytes_v1.py / arc_step_lm_v1.py, but Adam's learning
rate decays cosine from --lr to --lr-min over the update budget. Optional AdamW.
"""
from __future__ import annotations
import argparse
import json
import math
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from arc_lm_v1 import batched, bpc, evaluate  # noqa: E402
from arc_step_lm_v1 import ARCStepLM, RESULTS  # noqa: E402
from arc_step_lm_bytes_v1 import load_bytes  # noqa: E402


def train_cosine(data, steps, device, width, inner, lr, lr_min, batch, seq, seed, feedback=1.0,
                 adamw=False, weight_decay=0.01):
    torch.manual_seed(seed)
    model = ARCStepLM(data["vocab"], width=width, inner_steps=inner, seed=seed, feedback=feedback).to(device)
    if adamw:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = torch.Generator().manual_seed(seed + 1)
    for step in range(steps):
        frac = step / max(1, steps - 1)
        cur_lr = lr_min + (lr - lr_min) * 0.5 * (1.0 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = cur_lr
        x, y = batched(data["train"], batch, seq, rng, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 500 == 0 or step == 0:
            print(f"cos w={width} step {step + 1}/{steps} lr {cur_lr:.3g} ce {float(loss):.4f}", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=2048)
    ap.add_argument("--inner", type=int, default=2)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.0005)
    ap.add_argument("--lr-min", type=float, default=0.00005)
    ap.add_argument("--adamw", action="store_true")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="enwik8_20m.txt")
    ap.add_argument("--tag", default="")
    ap.add_argument("--save", type=str, default="")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    t_load = time.time()
    data = load_bytes(HERE / "data" / args.data)
    load_s = time.time() - t_load
    t0 = time.time()
    model = train_cosine(data, args.steps, device, args.width, args.inner, args.lr, args.lr_min,
                         args.batch, args.seq, args.seed, adamw=args.adamw,
                         weight_decay=args.weight_decay)
    if args.save:
        torch.save(model.state_dict(), args.save)
        print(f"saved checkpoint to {args.save}", flush=True)
    va = evaluate(model, data["val"], args.batch, args.seq, device)
    te = evaluate(model, data["test"], args.batch, args.seq, device)
    tag = args.tag or f"stepLM_bytes_cos_w{args.width}_in{args.inner}_{args.steps}_s{args.seed}"
    rec = {"study": "arc_step_lm_bytes_cosine_v1", "tag": tag, "vocab": 256, "data": args.data,
           "width": args.width, "inner_steps": args.inner, "steps": args.steps,
           "seq": args.seq, "lr": args.lr, "lr_min": args.lr_min, "schedule": "cosine",
           "optimizer": "adamw" if args.adamw else "adam", "weight_decay": args.weight_decay if args.adamw else 0.0,
           "seed": args.seed, "tie": False, "params": model.params(),
           "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
           "wall_seconds": time.time() - t0, "data_load_seconds": load_s, "device": str(device),
           "limits": "Derived architecture (learnable embedding/decoder; output feedback); byte-level vocab256 so bpc is bits per byte; cosine lr schedule; single seed/width; not Original ARC, not a frontier claim."}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()
PY