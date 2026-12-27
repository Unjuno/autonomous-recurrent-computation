"""Control task variants for the 4+4 phase-synchronization pilot.

variants (same inputs/data/training/schedule as phase_comm_learning):
- squares: product slots require A_i^2 instead of A_i*B_i (no cross-signal combination)
- permuted: product slots require A_{perm(i)}*B_i with non-cyclic perm=(0,2,3,1)
- retention: only A/B recall slots are trained/evaluated (no products)
All use width 56, cosine lr 12,000 updates, seeds 8501-8505.
"""
from __future__ import annotations
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import csv
import hashlib
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from arc.core import adam_update, loss_grad, rollout, AdamState  # noqa: E402
from phase_comm_learning import (draw, init_weight, LR, CLIP, BATCH, TRAIN, HORIZON,
                                 T_PRODUCT1, T_RECALL_A, T_RECALL_B, T_PRODUCT2)  # noqa: E402

PERM = (0, 2, 3, 1)


def active_for(variant):
    if variant == "retention":
        return T_RECALL_A + T_RECALL_B
    return T_PRODUCT1 + T_RECALL_A + T_RECALL_B + T_PRODUCT2


def target_vec(variant, cols, A, B):
    y = []
    for c in cols:
        if c in T_PRODUCT1:
            k = c - T_PRODUCT1[0]
            if variant == "squares":
                y.append(A[:, k] * A[:, k])
            elif variant == "permuted":
                y.append(A[:, PERM[k]] * B[:, k])
            else:
                y.append(A[:, k] * B[:, k])
        elif c in T_RECALL_A:
            k = c - T_RECALL_A[0]; y.append(A[:, k])
        elif c in T_RECALL_B:
            k = c - T_RECALL_B[0]; y.append(B[:, k])
        elif c in T_PRODUCT2:
            k = c - T_PRODUCT2[0]
            if variant == "squares":
                y.append(A[:, k] * A[:, k])
            elif variant == "permuted":
                y.append(A[:, PERM[k]] * B[:, k])
            else:
                y.append(A[:, k] * B[:, k])
    return np.stack(y, axis=1) if y else np.zeros((len(A), 0))


def run_one(job):
    variant, width, seed, updates = job
    cols = active_for(variant)
    times = np.array(cols, dtype=int)
    splits = draw(seed, width)
    x_tr, A_tr, B_tr = splits["train"]
    y_tr = target_vec(variant, cols, A_tr, B_tr)
    var = np.array([float(np.var(y_tr[:, k])) for k in range(len(cols))])
    var = np.where(var > 0, var, 1.0)
    iv = 1.0 / var
    w = init_weight(width, seed)
    opt = AdamState.zeros(w)
    rng_b = np.random.default_rng(seed + 2000)
    batch_idx = [rng_b.integers(0, TRAIN, BATCH) for _ in range(updates)]
    t0 = time.perf_counter()
    for step in range(updates):
        idx = batch_idx[step]
        _, g = loss_grad(x_tr[idx], y_tr[idx], w, HORIZON, times, iv)
        frac = step / max(1, updates - 1)
        lr_step = 3e-4 + (LR - 3e-4) * 0.5 * (1.0 + math.cos(math.pi * frac))
        w, opt = adam_update(w, opt, g, lr=lr_step, clip=CLIP)
    wall = time.perf_counter() - t0
    x_te, A_te, B_te = splits["test"]
    out = rollout(x_te, w, HORIZON)
    y_te = target_vec(variant, cols, A_te, B_te)
    nm = [float(np.mean((out[:, c] - y_te[:, k]) ** 2)) / var[k] for k, c in enumerate(cols)]
    per = {str(c + 1): nm[k] for k, c in enumerate(cols)}
    if variant == "retention":
        max_prod = None; pass_prod = None
        recall_cols = set(T_RECALL_A + T_RECALL_B)
        max_rec = max(nm[k] for k, c in enumerate(cols) if c in recall_cols)
    else:
        recall_cols = set(T_RECALL_A + T_RECALL_B)
        prod_cols = set(T_PRODUCT1 + T_PRODUCT2)
        max_rec = max(nm[k] for k, c in enumerate(cols) if c in recall_cols)
        max_prod = max(nm[k] for k, c in enumerate(cols) if c in prod_cols)
        pass_prod = bool(max_prod <= 0.01)
    return {
        "control": variant, "width": width, "seed": seed, "updates": updates,
        "max_product_nmse": "" if max_prod is None else max_prod,
        "max_recall_nmse": max_rec,
        "pass_product_001": "" if max_prod is None else pass_prod,
        "pass_recall_001": bool(max_rec <= 0.01),
        "pass_all_001": bool(max_rec <= 0.01 and (max_prod is None or max_prod <= 0.01)),
        "per_time": json.dumps(per, sort_keys=True),
        "wall_seconds": wall, "w_sha256": hashlib.sha256(w.tobytes()).hexdigest(),
    }, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["squares", "permuted", "retention"], required=True)
    ap.add_argument("--width", type=int, default=56)
    ap.add_argument("--seeds", default="8501,8502,8503,8504,8505")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--updates", type=int, default=12000)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    jobs = [(args.variant, args.width, s, args.updates) for s in seeds]
    rows, weights = [], {}
    with Pool(args.workers) as pool:
        for row, w in pool.imap_unordered(run_one, jobs):
            rows.append(row); weights[f"w{args.width}_s{row['seed']}"] = w
            print(row["control"], row["seed"], "prod", row["max_product_nmse"], "rec", row["max_recall_nmse"], flush=True)
    rows.sort(key=lambda r: r["seed"])
    tag = f"control_{args.variant}"
    with open(HERE / f"phase_comm_{tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    np.savez_compressed(HERE / f"phase_comm_{tag}_weights.npz", **weights)
    summary = {tag: {
        "n": len(rows), "updates": args.updates, "width": args.width,
        "pass_product": sum(bool(r["pass_product_001"]) for r in rows) if args.variant != "retention" else None,
        "pass_recall": sum(bool(r["pass_recall_001"]) for r in rows),
        "pass_all": sum(bool(r["pass_all_001"]) for r in rows),
        "median_max_product_nmse": float(np.median([float(r["max_product_nmse"]) for r in rows])) if args.variant != "retention" else None,
        "median_max_recall_nmse": float(np.median([float(r["max_recall_nmse"]) for r in rows])),
    }}
    (HERE / f"phase_comm_{tag}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
