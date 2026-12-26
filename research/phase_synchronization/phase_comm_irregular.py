"""Control task: non-periodic (irregular) output schedule for the 4+4 phase pilot.

Same Original ARC setup and inputs as phase_comm_learning.py, but the 16 required
outputs are placed at irregular times (avoiding a simple 4-step periodic phase):
products1 at 7,10,12,14; recall A at 17,18,20,22; recall B at 19,21,23,25;
products2 at 26,28,30,32. Horizon 32. If a model learns this equally, behavioral
success alone does not prove periodic phase synchronization (it may learn an
arbitrary time-indexed delay/output schedule).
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
from phase_comm_learning import draw, init_weight, LR, CLIP, BATCH, TRAIN  # noqa: E402

HORIZON = 32
T_PRODUCT1 = (6, 9, 11, 13)      # outputs 7,10,12,14
T_RECALL_A = (16, 17, 19, 21)    # 17,18,20,22
T_RECALL_B = (18, 20, 22, 24)    # 19,21,23,25
T_PRODUCT2 = (25, 27, 29, 31)    # 26,28,30,32
ACTIVE = T_PRODUCT1 + T_RECALL_A + T_RECALL_B + T_PRODUCT2


def targets(cols, A, B):
    y = []
    for c in cols:
        if c in T_PRODUCT1:
            k = T_PRODUCT1.index(c); y.append(A[:, k] * B[:, k])
        elif c in T_RECALL_A:
            k = T_RECALL_A.index(c); y.append(A[:, k])
        elif c in T_RECALL_B:
            k = T_RECALL_B.index(c); y.append(B[:, k])
        elif c in T_PRODUCT2:
            k = T_PRODUCT2.index(c); y.append(A[:, k] * B[:, k])
    return np.stack(y, axis=1)


def run_one(job):
    width, seed, updates = job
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
        frac = step / max(1, updates - 1)
        lr_step = 3e-4 + (LR - 3e-4) * 0.5 * (1.0 + math.cos(math.pi * frac))
        w, opt = adam_update(w, opt, g, lr=lr_step, clip=CLIP)
    wall = time.perf_counter() - t0
    x_te, A_te, B_te = splits["test"]
    out = rollout(x_te, w, HORIZON)
    y_te = targets(ACTIVE, A_te, B_te)
    def nm(cols):
        return [float(np.mean((out[:, c] - y_te[:, ACTIVE.index(c)]) ** 2)) / var[ACTIVE.index(c)] for c in cols]
    p1, ra, rb, p2 = nm(T_PRODUCT1), nm(T_RECALL_A), nm(T_RECALL_B), nm(T_PRODUCT2)
    max_prod = max(p1 + p2)
    max_rec = max(ra + rb)
    return {
        "control": "irregular_times", "width": width, "seed": seed, "updates": updates,
        "schedule": "cosine", "horizon": HORIZON,
        "max_product_nmse": max_prod, "max_recall_nmse": max_rec,
        "pass_product_001": bool(max_prod <= 0.01), "pass_recall_001": bool(max_rec <= 0.01),
        "pass_both_001": bool(max_prod <= 0.01 and max_rec <= 0.01),
        "per_time": json.dumps({"product1": p1, "recall_A": ra, "recall_B": rb, "product2": p2}),
        "wall_seconds": wall, "w_sha256": hashlib.sha256(w.tobytes()).hexdigest(),
    }, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="56")
    ap.add_argument("--seeds", default="8501,8502,8503,8504,8505")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--updates", type=int, default=12000)
    ap.add_argument("--tag", default="irregular_cos")
    args = ap.parse_args()
    widths = [int(x) for x in args.widths.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    jobs = [(w, s, args.updates) for w in widths for s in seeds]
    rows, weights = [], {}
    with Pool(args.workers) as pool:
        for row, w in pool.imap_unordered(run_one, jobs):
            rows.append(row)
            weights[f"w{row['width']}_s{row['seed']}"] = w
            print(f"w{row['width']} s{row['seed']}: prod={row['max_product_nmse']:.4g} "
                  f"rec={row['max_recall_nmse']:.4g} pass={row['pass_both_001']}", flush=True)
    rows.sort(key=lambda r: (r["width"], r["seed"]))
    with open(HERE / f"phase_comm_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    np.savez_compressed(HERE / f"phase_comm_{args.tag}_weights.npz", **weights)
    summary = {"tag": args.tag, "updates": args.updates, "control": "irregular_times", "widths": widths, "seeds": seeds,
               "summary": {}}
    for w in widths:
        rs = [r for r in rows if r["width"] == w]
        summary["summary"][f"w{w}"] = {
            "n": len(rs),
            "pass_product": sum(r["pass_product_001"] for r in rs),
            "pass_recall": sum(r["pass_recall_001"] for r in rs),
            "pass_both": sum(r["pass_both_001"] for r in rs),
            "median_max_product_nmse": float(np.median([r["max_product_nmse"] for r in rs])),
            "median_max_recall_nmse": float(np.median([r["max_recall_nmse"] for r in rs])),
        }
    (HERE / f"phase_comm_{args.tag}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
