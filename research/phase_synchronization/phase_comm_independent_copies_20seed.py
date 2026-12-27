"""Learned independent-copy control for the 4+4 phase-synchronization pilot.

Instead of one shared width-56 Original-ARC model solving all 16 outputs, train
4 independent copies, copy i responsible only for index i:
  product A_i*B_i at steps 8+i and 24+i, recall A_i at 16+i, recall B_i at 20+i.
Each copy uses the same architecture/width/data/schedule (cosine 12k updates).
Combined metrics cover all 16 outputs; total parameters and training/inference
cost are 4x the shared model. This is an independent-copy baseline control.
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


def times_for(i):
    return [(T_PRODUCT1[i], "prod"), (T_RECALL_A[i], "a"), (T_RECALL_B[i], "b"), (T_PRODUCT2[i], "prod")]


def run_one(job):
    width, seed, copy_i, updates = job
    splits = draw(seed, width)
    spec = sorted(times_for(copy_i))
    times = np.array([t for t, _ in spec], dtype=int)
    x_tr, A_tr, B_tr = splits["train"]
    def tgt(A, B):
        ys = []
        for t, kind in spec:
            k = None
            if t in T_PRODUCT1: k = T_PRODUCT1.index(t); ys.append(A[:, k] * B[:, k])
            elif t in T_PRODUCT2: k = T_PRODUCT2.index(t); ys.append(A[:, k] * B[:, k])
            elif t in T_RECALL_A: k = T_RECALL_A.index(t); ys.append(A[:, k])
            elif t in T_RECALL_B: k = T_RECALL_B.index(t); ys.append(B[:, k])
        return np.stack(ys, axis=1)
    y_tr = tgt(A_tr, B_tr)
    var = np.array([float(np.var(y_tr[:, k])) for k in range(len(times))])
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
    y_te = tgt(A_te, B_te)
    errs = {}
    for k, (t, kind) in enumerate(spec):
        errs[str(t + 1)] = float(np.mean((out[:, t] - y_te[:, k]) ** 2)) / var[k]
    return {"seed": seed, "copy_index": copy_i, "width": width, "updates": updates,
            "errors": json.dumps(errs, sort_keys=True),
            "max_error": max(errs.values()), "wall_seconds": wall,
            "w_sha256": hashlib.sha256(w.tobytes()).hexdigest()}, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=56)
    ap.add_argument("--seeds", default="8501,8502,8503,8504,8505")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--updates", type=int, default=12000)
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    jobs = [(args.width, s, i, args.updates) for s in seeds for i in range(4)]
    rows, weights = [], {}
    with Pool(args.workers) as pool:
        for row, w in pool.imap_unordered(run_one, jobs):
            rows.append(row); weights[f"s{row['seed']}_c{row['copy_index']}"] = w
            print(f"s{row['seed']} copy{row['copy_index']}: max_err={row['max_error']:.4g}", flush=True)
    rows.sort(key=lambda r: (r["seed"], r["copy_index"]))
    with open(HERE / "phase_comm_independent_copies_20seed_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    np.savez_compressed(HERE / "phase_comm_independent_copies_20seed_weights.npz", **weights)
    summary = {}
    for s in seeds:
        rs = [r for r in rows if r["seed"] == s]
        all_err = {}
        for r in rs:
            all_err.update(json.loads(r["errors"]))
        prod_errs = [v for k, v in all_err.items() if int(k) in list(range(8, 12)) + list(range(24, 28))]
        rec_errs = [v for k, v in all_err.items() if int(k) in list(range(16, 24))]
        summary[str(s)] = {
            "n_copies": 4, "max_product_nmse": max(prod_errs), "max_recall_nmse": max(rec_errs),
            "pass_product_001": bool(max(prod_errs) <= 0.01), "pass_recall_001": bool(max(rec_errs) <= 0.01),
            "pass_both_001": bool(max(prod_errs) <= 0.01 and max(rec_errs) <= 0.01),
            "combined_wall_seconds": sum(r["wall_seconds"] for r in rs),
        }
    out = {"width": args.width, "updates_per_copy": args.updates, "n_copies": 4,
           "total_params": 4 * args.width * args.width, "shared_params": args.width * args.width,
           "total_updates": 4 * args.updates,
           "summary_per_seed": summary,
           "n_pass_both": sum(v["pass_both_001"] for v in summary.values()), "n_seeds": len(seeds)}
    (HERE / "phase_comm_independent_copies_20seed_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
