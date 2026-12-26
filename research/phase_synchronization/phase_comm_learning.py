"""Autonomous learning pilot for the phase-synchronization / multi-loop hypothesis.

Original ARC only: initial state coords 0..7 carry independent A1..A4,B1..B4 in
U(-0.4,0.4), one-shot; a single dense W is trained; fixed activation; fixed
readout at coords 12,13. Required scalar outputs (1-based internal updates):
  8..11:  A1*B1..A4*B4      (products, first pass)
  16..19: A1..A4             (delayed recall A)
  20..23: B1..B4             (delayed recall B)
  24..27: A1*B1..A4*B4      (products, second pass)
No internal teachers / no loop or phase specification. Loss = equal-weight mean
of per-time NMSE normalized by training-set target variance.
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
from arc.core import activation, adam_update, loss_grad, rollout, AdamState  # noqa: E402

HORIZON = 27
# zero-based columns: 7..10 products, 15..18 A recall, 19..22 B recall, 23..26 products
T_PRODUCT1 = tuple(range(7, 11))
T_RECALL_A = tuple(range(15, 19))
T_RECALL_B = tuple(range(19, 23))
T_PRODUCT2 = tuple(range(23, 27))
ACTIVE = T_PRODUCT1 + T_RECALL_A + T_RECALL_B + T_PRODUCT2
LR = 0.003
CLIP = 1.0
BATCH = 32
UPDATES = 6000
TRAIN, VAL, TEST = 2048, 512, 2048
EXPLORE_SEEDS = tuple(range(8501, 8506))


def draw(seed, width):
    rng = np.random.default_rng(seed)
    n = TRAIN + VAL + TEST
    vals = rng.uniform(-0.4, 0.4, (n, 8))
    out = {}
    i = 0
    for name, m in (("train", TRAIN), ("val", VAL), ("test", TEST)):
        v = vals[i:i + m]
        x = np.zeros((m, width))
        x[:, :8] = v
        out[name] = (x, v[:, :4], v[:, 4:])
        i += m
    return out


def targets(cols, A, B):
    y = []
    for c in cols:
        if c in T_PRODUCT1:
            k = c - T_PRODUCT1[0]
            y.append(A[:, k] * B[:, k])
        elif c in T_RECALL_A:
            k = c - T_RECALL_A[0]
            y.append(A[:, k])
        elif c in T_RECALL_B:
            k = c - T_RECALL_B[0]
            y.append(B[:, k])
        elif c in T_PRODUCT2:
            k = c - T_PRODUCT2[0]
            y.append(A[:, k] * B[:, k])
    return np.stack(y, axis=1)


def init_weight(width, seed):
    rng = np.random.default_rng(seed + 1000)
    return rng.normal(size=(width, width)) / math.sqrt(width)


def run_one(job):
    width, seed, updates, schedule = job
    splits = draw(seed, width)
    x_tr, A_tr, B_tr = splits["train"]
    y_tr = targets(ACTIVE, A_tr, B_tr)
    var = np.array([float(np.var(y_tr[:, k])) for k in range(len(ACTIVE))])
    var = np.where(var > 0, var, 1.0)
    iv = 1.0 / var
    w = init_weight(width, seed)
    opt = AdamState.zeros(w)
    rng_b = np.random.default_rng(seed + 2000)
    batch_idx = [rng_b.integers(0, TRAIN, BATCH) for _ in range(updates)]
    t0 = time.perf_counter()
    for step in range(updates):
        idx = batch_idx[step]
        _, g = loss_grad(x_tr[idx], y_tr[idx], w, HORIZON, np.array(ACTIVE), iv)
        if schedule == "cosine":
            frac = step / max(1, updates - 1)
            lr_step = 3e-4 + (LR - 3e-4) * 0.5 * (1.0 + math.cos(math.pi * frac))
        else:
            lr_step = LR
        w, opt = adam_update(w, opt, g, lr=lr_step, clip=CLIP)
    wall = time.perf_counter() - t0
    x_te, A_te, B_te = splits["test"]
    out = rollout(x_te, w, HORIZON)
    y_te = targets(ACTIVE, A_te, B_te)

    def nmse_at(cols):
        vals = []
        for c in cols:
            k = ACTIVE.index(c)
            vals.append(float(np.mean((out[:, c] - y_te[:, k]) ** 2)) / var[k])
        return vals

    prod1 = nmse_at(T_PRODUCT1)
    recA = nmse_at(T_RECALL_A)
    recB = nmse_at(T_RECALL_B)
    prod2 = nmse_at(T_PRODUCT2)
    per_time = {
        "product1": prod1, "recall_A": recA, "recall_B": recB, "product2": prod2,
    }
    max_op = max(prod1 + prod2)
    max_ret = max(recA + recB)
    return {
        "width": width, "seed": seed, "updates": updates, "lr": LR, "schedule": schedule,
        "params": width * width,
        "max_product_nmse": max_op, "max_recall_nmse": max_ret,
        "pass_product_001": bool(max_op <= 0.01),
        "pass_recall_001": bool(max_ret <= 0.01),
        "pass_both_001": bool(max_op <= 0.01 and max_ret <= 0.01),
        "per_time": json.dumps(per_time),
        "wall_seconds": wall,
        "w_sha256": hashlib.sha256(w.tobytes()).hexdigest(),
    }, w


def main():
    global UPDATES
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="28,56")
    ap.add_argument("--seeds", default=",".join(map(str, EXPLORE_SEEDS)))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", default="explore")
    ap.add_argument("--updates", type=int, default=UPDATES)
    ap.add_argument("--schedule", choices=["constant", "cosine"], default="constant")
    args = ap.parse_args()
    UPDATES = args.updates
    widths = [int(x) for x in args.widths.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    jobs = [(w, s, UPDATES, args.schedule) for w in widths for s in seeds]
    rows, weights = [], {}
    with Pool(args.workers) as pool:
        for row, w in pool.imap_unordered(run_one, jobs):
            rows.append(row)
            weights[f"w{row['width']}_s{row['seed']}"] = w
            print(f"w{row['width']} s{row['seed']}: prod_max={row['max_product_nmse']:.4g} "
                  f"rec_max={row['max_recall_nmse']:.4g} pass_both={row['pass_both_001']} "
                  f"wall={row['wall_seconds']:.1f}s", flush=True)
    rows.sort(key=lambda r: (r["width"], r["seed"]))
    with open(HERE / f"phase_comm_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    np.savez_compressed(HERE / f"phase_comm_{args.tag}_weights.npz", **weights)
    summary = {}
    for w in widths:
        rs = [r for r in rows if r["width"] == w]
        summary[f"w{w}"] = {
            "n": len(rs),
            "pass_product": sum(r["pass_product_001"] for r in rs),
            "pass_recall": sum(r["pass_recall_001"] for r in rs),
            "pass_both": sum(r["pass_both_001"] for r in rs),
            "median_max_product_nmse": float(np.median([r["max_product_nmse"] for r in rs])),
            "median_max_recall_nmse": float(np.median([r["max_recall_nmse"] for r in rs])),
        }
    out = {"tag": args.tag, "updates": UPDATES, "schedule": args.schedule, "widths": widths, "seeds": seeds, "summary": summary}
    (HERE / f"phase_comm_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
