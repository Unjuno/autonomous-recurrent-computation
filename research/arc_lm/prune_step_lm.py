"""Magnitude pruning + fine-tune for byte-level step-loop LM (derived architecture).

Loads a trained ARCStepLM checkpoint, zeros the smallest-magnitude weights in W
(and optionally embedding/head) to the requested sparsity, then fine-tunes with
CE (Adam) while keeping pruned weights zero. Reports nonzero counts and bpc.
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
from arc_lm_v1 import batched, bpc, evaluate, load_bytes  # noqa: E402
from arc_step_lm_v1 import ARCStepLM, RESULTS  # noqa: E402


def prune_tensor(t, sparsity):
    if sparsity <= 0:
        return torch.ones_like(t, dtype=torch.bool)
    flat = t.detach().abs().flatten()
    k = int(flat.numel() * sparsity)
    if k <= 0:
        return torch.ones_like(t, dtype=torch.bool)
    thr = torch.kthvalue(flat, k).values
    return t.detach().abs() > thr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--inner", type=int, default=2)
    ap.add_argument("--sparsity", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.0001)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="enwik8_20m.txt")
    ap.add_argument("--tag", default="")
    ap.add_argument("--save", type=str, default="")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / args.data)
    model = ARCStepLM(data["vocab"], width=args.width, inner_steps=args.inner, seed=args.seed).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    # build masks on W (and head/emb optional; here W only for safety)
    with torch.no_grad():
        maskW = prune_tensor(model.W, args.sparsity)
        model.W.data.mul_(maskW)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = torch.Generator().manual_seed(args.seed + 1)
    t0 = time.time()
    for step in range(args.steps):
        x, y = batched(data["train"], args.batch, args.seq, rng, device)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        # zero gradients on pruned weights
        if model.W.grad is not None:
            model.W.grad.mul_(maskW)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            model.W.data.mul_(maskW)
        if (step + 1) % 500 == 0 or step == 0:
            print(f"prune sp={args.sparsity} step {step + 1}/{args.steps} ce {float(loss):.4f}", flush=True)
    va = evaluate(model, data["val"], args.batch, args.seq, device)
    te = evaluate(model, data["test"], args.batch, args.seq, device)
    nonzero = int(maskW.sum().item())
    total = maskW.numel()
    rec = {"study": "prune_step_lm", "tag": args.tag or f"prune_w{args.width}_sp{args.sparsity}",
           "width": args.width, "inner": args.inner, "sparsity": args.sparsity,
           "params": model.params(), "nonzero_W": nonzero, "total_W": total,
           "actual_sparsity_W": 1 - nonzero / total,
           "steps": args.steps, "lr": args.lr, "seed": args.seed,
           "val_bpc": bpc(va), "test_bpc": bpc(te), "wall_seconds": time.time() - t0,
           "device": str(device),
           "limits": "Derived architecture; magnitude pruning on W only; fine-tune with CE; single seed; not Original ARC."}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{rec['tag']}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    if args.save:
        torch.save(model.state_dict(), args.save)
        print(f"saved pruned checkpoint to {args.save}", flush=True)
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()
PY