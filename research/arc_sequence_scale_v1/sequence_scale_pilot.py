"""Pure Original ARC sequence-transduction scaling pilot.

Fixed arc/core.py dynamics: one-shot input, single dense shared W, fixed
piecewise-quadratic activation, fixed differential readout (12,13), no
learned head/embedding/injection. Input symbols are placed once in initial
state coords 0..L-1; outputs are read as scalar codes at L consecutive
internal updates (start time 3, horizon L+2) and decoded by nearest fixed
code. Tasks: copy, reverse, swap_pairs. Lengths 6/10, widths 28/56/112,
seeds 201-203, 2000 Adam updates batch32 FP64, same data/batch streams.

This is the pure one-shot-vector sequence protocol (like research/sequence_pilot),
not token reinjection. Derived benchmark pilot; no frontier claim.
"""
from __future__ import annotations
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import csv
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

K = 6
CODES = np.array([-0.75, -0.45, -0.15, 0.15, 0.45, 0.75], dtype=np.float64)
TRAIN, VAL, TEST = 4096, 1024, 2048
BATCH = 32
LR = 1e-3
START_TIME = 3  # 1-based; output columns start_time-1 .. start_time+L-2
TASKS = ("copy", "reverse", "swap_pairs")
DATA_CACHE = {}


def sample_unique(rng, n, total):
    out = np.empty(n, dtype=np.int64)
    seen = set()
    i = 0
    while i < n:
        draw = rng.integers(0, total, size=max(256, (n - i) * 2))
        for z in draw:
            zi = int(z)
            if zi not in seen:
                seen.add(zi)
                out[i] = zi
                i += 1
                if i == n:
                    break
    return out


def build_data(length, data_seed):
    key = (length, data_seed)
    if key in DATA_CACHE:
        return DATA_CACHE[key]
    rng = np.random.default_rng(data_seed)
    total = K ** length
    split_ids = {}
    for name, n in (("train", TRAIN), ("val", VAL), ("test", TEST)):
        ids = sample_unique(rng, n, total)
        powers = K ** np.arange(length - 1, -1, -1, dtype=np.int64)
        split_ids[name] = ((ids[:, None] // powers[None, :]) % K).astype(np.int64)
    DATA_CACHE[key] = split_ids
    return split_ids


def apply_task(idx, task):
    if task == "copy":
        return idx.copy()
    if task == "reverse":
        return idx[:, ::-1].copy()
    if task == "swap_pairs":
        return idx.reshape(idx.shape[0], idx.shape[1] // 2, 2)[:, :, ::-1].reshape(idx.shape).copy()
    raise ValueError(task)


def init_w(n, seed):
    rng = np.random.default_rng(seed + 1000)
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    return q * np.where(np.diag(r) >= 0, 1.0, -1.0)


def evaluate(x, y_idx, y_codes, w, times, steps):
    pred = rollout(x, w, steps)[:, times]
    mse = float(np.mean((pred - y_codes) ** 2))
    dec = np.argmin(np.abs(pred[:, :, None] - CODES[None, None, :]), axis=2)
    tok = float(np.mean(dec == y_idx))
    exact = float(np.mean(np.all(dec == y_idx, axis=1)))
    return mse, tok, exact


def run_one(job):
    task, length, width, seed, updates, ckpt_every = job
    steps = length + 2
    times = np.arange(START_TIME - 1, START_TIME - 1 + length)
    data = build_data(length, 7100 + length)
    x_tr = np.zeros((TRAIN, width))
    x_val = np.zeros((VAL, width))
    x_te = np.zeros((TEST, width))
    for name, x, idx in (("train", x_tr, data["train"]), ("val", x_val, data["val"]),
                         ("test", x_te, data["test"])):
        y = apply_task(idx, task)
        x[:, :length] = CODES[idx]
        if name == "train":
            y_tr_idx, y_tr = y, CODES[y]
        elif name == "val":
            y_val_idx, y_val = y, CODES[y]
        else:
            y_te_idx, y_te = y, CODES[y]
    w = init_w(width, seed)
    opt = AdamState.zeros(w)
    rng_b = np.random.default_rng(seed + 2000)
    batch_idx = [rng_b.integers(0, TRAIN, BATCH) for _ in range(updates)]
    iv = np.ones(length)
    curve = []
    gate_val_099, gate_val_100 = None, None
    t0 = time.perf_counter()
    for step in range(updates):
        idx = batch_idx[step]
        loss, g = loss_grad(x_tr[idx], y_tr[idx], w, steps, times, iv)
        w, opt = adam_update(w, opt, g, lr=LR, clip=1.0)
        if (step + 1) % ckpt_every == 0 or step == 0:
            vmse, vtok, vexact = evaluate(x_val, y_val_idx, y_val, w, times, steps)
            curve.append([step + 1, vmse, vtok, vexact])
            if gate_val_099 is None and vexact >= 0.99:
                gate_val_099 = step + 1
            if gate_val_100 is None and vexact >= 1.0:
                gate_val_100 = step + 1
    wall = time.perf_counter() - t0
    vmse, vtok, vexact = evaluate(x_val, y_val_idx, y_val, w, times, steps)
    tmse, ttok, texact = evaluate(x_te, y_te_idx, y_te, w, times, steps)
    return {
        "task": task, "length": length, "width": width, "seed": seed,
        "horizon": steps, "start_time": START_TIME, "updates": updates,
        "lr": LR, "batch": BATCH, "params": width * width,
        "mac_per_example": steps * width * width,
        "val_mse": vmse, "val_token_acc": vtok, "val_exact_acc": vexact,
        "test_mse": tmse, "test_token_acc": ttok, "test_exact_acc": texact,
        "first_val_exact_ge099": gate_val_099,
        "first_val_exact_eq100": gate_val_100,
        "pass_val_exact_099": bool(vexact >= 0.99),
        "pass_test_exact_099": bool(texact >= 0.99),
        "pass_test_exact_100": bool(texact >= 1.0),
        "wall_seconds": wall,
    }, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--lengths", default="6,10")
    ap.add_argument("--widths", default="28,56,112")
    ap.add_argument("--seeds", default="201,202,203")
    ap.add_argument("--updates", type=int, default=2000)
    ap.add_argument("--checkpoint-every", type=int, default=250)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="seq_scale_v1")
    args = ap.parse_args()
    tasks = args.tasks.split(",")
    lengths = [int(x) for x in args.lengths.split(",")]
    widths = [int(x) for x in args.widths.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    jobs = [(t, L, w, s, args.updates, args.checkpoint_every)
            for t in tasks for L in lengths for w in widths for s in seeds]
    rows, curves = [], []
    with Pool(args.workers) as pool:
        for row, curve in pool.imap_unordered(run_one, jobs):
            rows.append(row)
            curves.append({"task": row["task"], "length": row["length"],
                           "width": row["width"], "seed": row["seed"], "curve": curve})
            print(f"{row['task']} L{row['length']} N{row['width']} s{row['seed']}: "
                  f"val_exact={row['val_exact_acc']:.3f} test_exact={row['test_exact_acc']:.3f} "
                  f"test_tok={row['test_token_acc']:.3f} mse={row['test_mse']:.4g} "
                  f"wall={row['wall_seconds']:.1f}s", flush=True)
    rows.sort(key=lambda r: (r["task"], r["length"], r["width"], r["seed"]))
    with open(HERE / f"arc_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for t in tasks:
        summary[t] = {}
        for L in lengths:
            summary[t][str(L)] = {}
            for w in widths:
                rs = [r for r in rows if r["task"] == t and r["length"] == L and r["width"] == w]
                gates = [r["first_val_exact_ge099"] for r in rs if r["first_val_exact_ge099"] is not None]
                summary[t][str(L)][str(w)] = {
                    "n": len(rs), "params": w * w, "horizon": L + 2,
                    "mac_per_example": (L + 2) * w * w,
                    "pass_val_exact_099": sum(r["pass_val_exact_099"] for r in rs),
                    "pass_test_exact_099": sum(r["pass_test_exact_099"] for r in rs),
                    "pass_test_exact_100": sum(r["pass_test_exact_100"] for r in rs),
                    "median_val_exact_acc": float(np.median([r["val_exact_acc"] for r in rs])),
                    "median_test_exact_acc": float(np.median([r["test_exact_acc"] for r in rs])),
                    "min_test_exact_acc": float(np.min([r["test_exact_acc"] for r in rs])),
                    "max_test_exact_acc": float(np.max([r["test_exact_acc"] for r in rs])),
                    "median_test_token_acc": float(np.median([r["test_token_acc"] for r in rs])),
                    "median_test_mse": float(np.median([r["test_mse"] for r in rs])),
                    "gate_val_099_median": float(np.median(gates)) if gates else None,
                    "median_wall_seconds": float(np.median([r["wall_seconds"] for r in rs])),
                }
    out = {
        "study": "arc_sequence_scale_v1",
        "description": "Original ARC one-shot-vector symbolic sequence transduction: copy/reverse/swap_pairs, lengths 6/10, widths 28/56/112, 3 seeds, 2000 Adam updates.",
        "tasks": tasks, "lengths": lengths, "widths": widths, "seeds": seeds,
        "updates": args.updates, "batch": BATCH, "lr": LR,
        "start_time_one_based": START_TIME, "codes": CODES.tolist(),
        "summary": summary,
        "limits": "Derived sequence pilot only: fixed 6-symbol synthetic permutations, scalar-code output decoding, CPU FP64, 3 seeds; no natural language or frontier claim.",
    }
    (HERE / f"arc_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (HERE / f"arc_{args.tag}_curves.json").write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
