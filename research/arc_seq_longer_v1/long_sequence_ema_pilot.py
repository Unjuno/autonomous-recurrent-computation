"""Length-16 Original ARC sequence pilot with EMA(0.99) weight averaging.

Reuses the exact protocol/data/init/batch stream of long_sequence_pilot.py
(L=16, tasks copy/reverse/swap_pairs, widths56/112/224, seeds301-303, 2000
Adam lr1e-3 updates, horizon18, start time3, input slots excluding readout).
From each trajectory evaluates raw final and EMA(0.99) weights; tests whether
EMA improves longer-sequence exact accuracy at zero added inference cost.
"""
from __future__ import annotations
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from arc.core import adam_update, loss_grad, rollout, AdamState  # noqa: E402
from long_sequence_pilot import (  # noqa: E402
    BATCH, CODES, LENGTH, LR, SLOTS, START_TIME, TASKS, TRAIN, VAL, TEST,
    apply_task, build_data, evaluate, init_w,
)


def run_one(job):
    task, width, seed, updates, ckpt_every = job
    length = LENGTH
    steps = length + 2
    times = np.arange(START_TIME - 1, START_TIME - 1 + length)
    data = build_data(length, 7100 + length)
    slots = SLOTS[:length]
    x_tr = np.zeros((TRAIN, width))
    x_val = np.zeros((VAL, width))
    x_te = np.zeros((TEST, width))
    for name, x, idx in (("train", x_tr, data["train"]), ("val", x_val, data["val"]),
                         ("test", x_te, data["test"])):
        y = apply_task(idx, task)
        x[:, slots] = CODES[idx]
        if name == "train":
            y_tr_idx, y_tr = y, CODES[y]
        elif name == "val":
            y_val_idx, y_val = y, CODES[y]
        else:
            y_te_idx, y_te = y, CODES[y]
    w = init_w(width, seed)
    ema = w.copy()
    opt = AdamState.zeros(w)
    rng_b = np.random.default_rng(seed + 2000)
    batch_idx = [rng_b.integers(0, TRAIN, BATCH) for _ in range(updates)]
    iv = np.ones(length)
    curve = []
    t0 = time.perf_counter()
    for step in range(updates):
        idx = batch_idx[step]
        _, g = loss_grad(x_tr[idx], y_tr[idx], w, steps, times, iv)
        w, opt = adam_update(w, opt, g, lr=LR, clip=1.0)
        ema = 0.99 * ema + 0.01 * w
        if (step + 1) % ckpt_every == 0 or step == 0:
            _, vtok, vexact = evaluate(x_val, y_val_idx, y_val, w, times, steps)
            curve.append([step + 1, vtok, vexact])
    wall = time.perf_counter() - t0
    row = {
        "task": task, "length": length, "width": width, "seed": seed,
        "horizon": steps, "updates": updates, "lr": LR, "batch": BATCH,
        "params": width * width, "mac_per_example": steps * width * width,
        "wall_seconds": wall,
    }
    for tag, wv in (("raw", w), ("ema099", ema)):
        vm, vt, ve = evaluate(x_val, y_val_idx, y_val, wv, times, steps)
        tm, tt, te = evaluate(x_te, y_te_idx, y_te, wv, times, steps)
        row[f"{tag}_val_mse"] = vm
        row[f"{tag}_val_token_acc"] = vt
        row[f"{tag}_val_exact_acc"] = ve
        row[f"{tag}_test_mse"] = tm
        row[f"{tag}_test_token_acc"] = tt
        row[f"{tag}_test_exact_acc"] = te
        row[f"{tag}_pass_test_exact_099"] = bool(te >= 0.99)
        row[f"{tag}_pass_test_exact_100"] = bool(te == 1.0)
    return row, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--widths", default="56,112,224")
    ap.add_argument("--seeds", default="301,302,303")
    ap.add_argument("--updates", type=int, default=2000)
    ap.add_argument("--checkpoint-every", type=int, default=250)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="long_seq_ema_v1")
    args = ap.parse_args()
    tasks = args.tasks.split(",")
    widths = [int(x) for x in args.widths.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    jobs = [(t, w, s, args.updates, args.checkpoint_every)
            for t in tasks for w in widths for s in seeds]
    rows, curves = [], []
    with Pool(args.workers) as pool:
        for row, curve in pool.imap_unordered(run_one, jobs):
            rows.append(row)
            curves.append({"task": row["task"], "width": row["width"],
                           "seed": row["seed"], "curve": curve})
            print(f"{row['task']} L16 N{row['width']} s{row['seed']}: "
                  f"raw_exact={row['raw_test_exact_acc']:.4f} ema_exact={row['ema099_test_exact_acc']:.4f} "
                  f"raw_pass099={row['raw_pass_test_exact_099']} ema_pass099={row['ema099_pass_test_exact_099']} "
                  f"wall={row['wall_seconds']:.1f}s", flush=True)
    rows.sort(key=lambda r: (r["task"], r["width"], r["seed"]))
    with open(HERE / f"arc_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for t in tasks:
        summary[t] = {}
        for w in widths:
            rs = [r for r in rows if r["task"] == t and r["width"] == w]
            c = {"n": len(rs), "params": w * w, "horizon": 18,
                 "mac_per_example": 18 * w * w}
            for tag in ("raw", "ema099"):
                vals = [r[f"{tag}_test_exact_acc"] for r in rs]
                c[tag] = {
                    "median_test_exact_acc": float(np.median(vals)),
                    "min_test": float(np.min(vals)), "max_test": float(np.max(vals)),
                    "median_test_mse": float(np.median([r[f"{tag}_test_mse"] for r in rs])),
                    "pass_test_exact_099": sum(r[f"{tag}_pass_test_exact_099"] for r in rs),
                    "pass_test_exact_100": sum(r[f"{tag}_pass_test_exact_100"] for r in rs),
                    "paired_wins_vs_raw": sum(r[f"{tag}_test_exact_acc"] > r["raw_test_exact_acc"] for r in rs),
                    "paired_mse_wins_vs_raw": sum(r[f"{tag}_test_mse"] < r["raw_test_mse"] for r in rs),
                }
            summary[t][str(w)] = c
    out = {
        "study": "arc_long_sequence_ema_v1",
        "description": "Length16 Original ARC sequence pilot (fresh seeds301-303, 3 widths) evaluating raw vs EMA0.99 from identical trajectories.",
        "tasks": tasks, "length": 16, "widths": widths, "seeds": seeds,
        "updates": args.updates, "summary": summary,
        "limits": "Derived longer-sequence EMA pilot; fixed 6-symbol permutations, scalar code IO, 3 seeds, CPU FP64; no natural language/frontier claim.",
    }
    (HERE / f"arc_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (HERE / f"arc_{args.tag}_curves.json").write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
