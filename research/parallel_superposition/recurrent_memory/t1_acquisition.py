"""T1 autonomous acquisition on Original ARC (width 14/28, width-only learning).

Task (PLAN.md T1): initial coordinates 0,1 carry independent a,b ~ U(-0.4,0.4),
one-shot input, shared dense W only, fixed activation and readout r at 12,13.
Required outputs at internal updates:
  a recall:   8,16,24       (zero-based 7,15,23)
  a square:   10,18         (zero-based 9,17)   [variant square]
  b control:  12,20         (zero-based 11,19)
Variants replace the operation by a^4 ("fourth") or by a*b ("mul") where applicable.
Groups per run set: retention (recall+b), operation (op+b), joint (recall+op+b),
swapped (recall+op(b)+b).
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
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from arc.core import adam_update, loss_grad, rollout, AdamState  # noqa: E402

N = 14
STEPS = 24
RECALL_T = (7, 15, 23)     # o_8, o_16, o_24 (0-based columns)
OP_T = (9, 17)             # o_10, o_18
B_T = (11, 19)             # o_12, o_20
LR = 0.003
CLIP = 1.0
BATCH = 32
UPDATES = 6000
TRAIN, SEARCH, THRESH, TEST = 2048, 512, 512, 2048
EXPLORE_SEEDS = tuple(range(8101, 8106))
CONFIRM_SEEDS = tuple(range(8201, 8221))


def draw_data(seed, width):
    rng = np.random.default_rng(seed)
    ab = rng.uniform(-0.4, 0.4, (TRAIN + SEARCH + THRESH + TEST, 2))
    splits = {}
    i = 0
    for name, n in (("train", TRAIN), ("search", SEARCH), ("thresh", THRESH), ("test", TEST)):
        a = ab[i:i + n, 0]
        b = ab[i:i + n, 1]
        x = np.zeros((n, width))
        x[:, 0] = a
        x[:, 1] = b
        splits[name] = (x, a, b)
        i += n
    return splits


def op_value(variant, a, b):
    if variant == "square":
        return a * a
    if variant == "fourth":
        return a ** 4
    if variant == "mul":
        return a * b
    raise ValueError(variant)


def group_spec(variant, group):
    """Return (times, target_kind) sorted by time column."""
    spec = []
    if group in ("retention", "joint", "swapped"):
        for t in RECALL_T:
            spec.append((t, "a"))
    if group in ("operation", "joint"):
        for t in OP_T:
            spec.append((t, "op_a"))
    if group == "swapped":
        for t in OP_T:
            spec.append((t, "op_b"))
    for t in B_T:
        spec.append((t, "b"))
    spec.sort()
    return spec


def make_targets(spec, variant, a, b):
    cols = []
    for t, kind in spec:
        if kind == "a":
            cols.append(a)
        elif kind == "b":
            cols.append(b)
        elif kind == "op_a":
            cols.append(op_value(variant, a, b))
        elif kind == "op_b":
            cols.append(op_value(variant, b, a))
        else:
            raise ValueError(kind)
    return np.stack(cols, axis=1) if cols else np.zeros((len(a), 0))


def init_weight(width, seed):
    rng = np.random.default_rng(seed + 1000)
    return rng.normal(size=(width, width)) / math.sqrt(width)


def run_one(job):
    variant, width, seed, group = job
    splits = draw_data(seed, width)
    spec = group_spec(variant, group)
    times = np.array([t for t, _ in spec], dtype=int)
    x_tr, a_tr, b_tr = splits["train"]
    y_tr = make_targets(spec, variant, a_tr, b_tr)
    var = np.array([float(np.var(y_tr[:, k])) for k in range(len(times))])
    var = np.where(var > 0, var, 1.0)
    iv = 1.0 / var
    w = init_weight(width, seed)
    opt = AdamState.zeros(w)
    rng_b = np.random.default_rng(seed + 2000)
    batch_idx = [rng_b.integers(0, TRAIN, BATCH) for _ in range(UPDATES)]
    t0 = time.perf_counter()
    for step in range(UPDATES):
        idx = batch_idx[step]
        _, g = loss_grad(x_tr[idx], y_tr[idx], w, STEPS, times, iv)
        w, opt = adam_update(w, opt, g, lr=LR, clip=CLIP)
    wall = time.perf_counter() - t0
    # evaluation on independent final test
    x_te, a_te, b_te = splits["test"]
    out = rollout(x_te, w, STEPS)  # (TEST, STEPS)
    y_te = make_targets(spec, variant, a_te, b_te)
    per_time = {}
    for k, (t, kind) in enumerate(spec):
        mse = float(np.mean((out[:, t] - y_te[:, k]) ** 2))
        per_time[str(t + 1)] = {"kind": kind, "nmse": mse / var[k]}
    # full main-task evaluation at all required times (a-recall, op-of-a, b)
    main_spec = sorted([(t, "a") for t in RECALL_T] + [(t, "op_a") for t in OP_T] + [(t, "b") for t in B_T])
    if variant == "mul":
        main_spec = sorted([(t, "a") for t in RECALL_T] + [(t, "op_a") for t in OP_T] + [(t, "b") for t in B_T])
    y_main_tr = make_targets(main_spec, variant, a_tr, b_tr)
    var_main = np.array([float(np.var(y_main_tr[:, k])) for k in range(len(main_spec))])
    var_main = np.where(var_main > 0, var_main, 1.0)
    y_main_te = make_targets(main_spec, variant, a_te, b_te)
    main_nmse = {}
    for k, (t, kind) in enumerate(main_spec):
        main_nmse[f"{t + 1}_{kind}"] = float(np.mean((out[:, t] - y_main_te[:, k]) ** 2)) / var_main[k]
    req_times = set(times.tolist())
    unres = [t for t in range(STEPS) if t not in req_times]
    un_mse = float(np.mean(out[:, unres] ** 2)) if unres else 0.0
    un_max = float(np.max(np.abs(out[:, unres]))) if unres else 0.0
    un_norm = un_mse / float(np.var(a_tr))
    pass_group = bool(all(v["nmse"] <= 0.01 for v in per_time.values()))
    pass_main = bool(all(v <= 0.01 for v in main_nmse.values()))
    return {
        "variant": variant, "width": width, "seed": seed, "group": group,
        "times": [int(t + 1) for t, _ in spec],
        "test_nmse_per_time": json.dumps(per_time, sort_keys=True),
        "max_req_nmse": max([v["nmse"] for v in per_time.values()], default=float("nan")),
        "pass_group": pass_group,
        "main_task_max_nmse": max(main_nmse.values()),
        "pass_main_task": pass_main,
        "unrewarded_mse": un_mse, "unrewarded_max_abs": un_max,
        "unrewarded_nmse_var_a": un_norm,
        "wall_seconds": wall,
        "width2_params": width * width,
        "w_sha256": __import__("hashlib").sha256(w.tobytes()).hexdigest(),
    }


def aggregate(rows, path):
    agg = {}
    for r in rows:
        key = f"{r['variant']}|w{r['width']}|{r['group']}"
        agg.setdefault(key, []).append(r)
    summary = {}
    for key, items in sorted(agg.items()):
        summary[key] = {
            "n": len(items),
            "pass_group": int(sum(bool(x["pass_group"]) for x in items)),
            "pass_main_task": int(sum(bool(x["pass_main_task"]) for x in items)),
            "median_max_req_nmse": float(np.median([x["max_req_nmse"] for x in items])),
            "median_main_max_nmse": float(np.median([x["main_task_max_nmse"] for x in items])),
            "median_unrewarded_mse": float(np.median([x["unrewarded_mse"] for x in items])),
            "seeds": [x["seed"] for x in items],
        }
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["explore", "confirm"], default="explore")
    ap.add_argument("--variants", default="square")
    ap.add_argument("--widths", default="14,28")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    variants = args.variants.split(",")
    widths = [int(x) for x in args.widths.split(",")]
    if args.seeds:
        seeds = [int(x) for x in args.seeds.split(",")]
    else:
        seeds = list(EXPLORE_SEEDS if args.phase == "explore" else CONFIRM_SEEDS)
    groups = ["retention", "operation", "joint", "swapped"]
    jobs = [(v, w, s, g) for v in variants for w in widths for s in seeds for g in groups]
    tag = args.tag or f"t1_{args.phase}_" + "_".join(variants) + "_w" + "-".join(map(str, widths))
    out_csv = HERE / f"{tag}_runs.csv"
    rows = []
    t0 = time.time()
    with Pool(args.workers) as pool, open(out_csv, "w", newline="", encoding="utf-8") as f:
        wr = None
        for row in pool.imap_unordered(run_one, jobs):
            if wr is None:
                wr = csv.DictWriter(f, fieldnames=list(row.keys()))
                wr.writeheader()
            wr.writerow(row)
            f.flush()
            rows.append(row)
            print(f"{row['variant']} w{row['width']} s{row['seed']} {row['group']}: "
                  f"pass_group={row['pass_group']} max_req={row['max_req_nmse']:.4g} "
                  f"main={row['main_task_max_nmse']:.4g} wall={row['wall_seconds']:.1f}s", flush=True)
    summary = aggregate(rows, HERE / f"{tag}_aggregate.json")
    print(json.dumps({"tag": tag, "runs": len(rows), "seconds": time.time() - t0, "aggregate": summary}, indent=2))


if __name__ == "__main__":
    main()
