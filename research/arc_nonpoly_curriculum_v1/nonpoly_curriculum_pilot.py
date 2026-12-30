"""Low-added-MAC nonpolynomial rescue: horizon/time schedule and curriculum.

Frozen Original ARC (arc/core.py unchanged). Tests the original nonpoly
three-output task at widths 112/224, seeds 9701-9704, fixed data seed 9700:
  - baseline_h6: full nonpoly at h6 times [1,3,5], 6000 updates
  - pretrain_sin_1000 / pretrain_sin_2000: first N updates train only sin at
    time1, then full nonpoly (same inference MAC as h6, same total updates)
  - sin_weight3: full nonpoly with loss weight 3 on sin (same inference MAC)
  - full_h6_12k: full nonpoly h6 for 12000 updates (2x training, same inference MAC)
  - h8: full nonpoly horizon8 times [2,5,7] (1.33x inference MAC)
  - h10: full nonpoly horizon10 times [3,6,9] (1.67x inference MAC)
Compares raw and EMA(0.99) weights from the same trajectory. Derived
optimization/horizon pilot only; no architecture change.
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

LR_HI, LR_LO, WD = 0.003, 0.0003, 0.01
CLIP = 1.0
BATCH = 32
TRAIN, VAL, TEST = 2048, 512, 2048
DATA_SEED = 9700

ARMS = {
    "baseline_h6": {"horizon": 6, "times": [1, 3, 5], "updates": 6000, "mode": "full"},
    "pretrain_sin_1000": {"horizon": 6, "times": [1, 3, 5], "updates": 6000, "mode": "pretrain_sin", "pre": 1000},
    "pretrain_sin_2000": {"horizon": 6, "times": [1, 3, 5], "updates": 6000, "mode": "pretrain_sin", "pre": 2000},
    "sin_weight3": {"horizon": 6, "times": [1, 3, 5], "updates": 6000, "mode": "weight3"},
    "full_h6_12k": {"horizon": 6, "times": [1, 3, 5], "updates": 12000, "mode": "full"},
    "h8": {"horizon": 8, "times": [2, 5, 7], "updates": 6000, "mode": "full"},
    "h10": {"horizon": 10, "times": [3, 6, 9], "updates": 6000, "mode": "full"},
}


def targets(raw):
    u, v = raw[:, 0], raw[:, 1]
    sin_t = 0.5 * np.sin(np.pi * u)
    abs_t = 0.5 * np.abs(v)
    rat_t = 0.5 * u / (1.0 + v * v)
    return np.column_stack([sin_t, abs_t, rat_t])


def draw(width):
    rng = np.random.default_rng(DATA_SEED)
    n = TRAIN + VAL + TEST
    raw = rng.uniform(-1.0, 1.0, (n, 2))
    out = {}
    i = 0
    for name, m in (("train", TRAIN), ("val", VAL), ("test", TEST)):
        v = raw[i:i + m]
        x = np.zeros((m, width))
        x[:, :2] = v
        out[name] = (x, v)
        i += m
    return out


def init_w(seed, width):
    rng = np.random.default_rng(seed + 1000)
    return rng.normal(size=(width, width)) / np.sqrt(width)


def eval_nmse(x, w, y, iv, horizon, times):
    pred = rollout(x, w, horizon)[:, times]
    per = np.mean((pred - y) ** 2, axis=0) * iv
    return float(np.max(per)), [float(v) for v in per]


def run_one(job):
    arm, width, seed = job
    spec = ARMS[arm]
    horizon = spec["horizon"]
    times = np.array(spec["times"], dtype=int)
    updates = spec["updates"]
    sp = draw(width)
    x_tr, raw_tr = sp["train"]
    x_val, raw_val = sp["val"]
    x_te, raw_te = sp["test"]
    y_tr, y_val, y_te = targets(raw_tr), targets(raw_val), targets(raw_te)
    var = np.var(y_tr, axis=0)
    iv = 1.0 / np.where(var > 0, var, 1.0)
    y_sin_tr = y_tr[:, :1]
    times_sin = np.array([times[0]], dtype=int)
    iv_sin = iv[:1]
    iv_use = np.array([3.0 * iv[0], iv[1], iv[2]]) if spec["mode"] == "weight3" else iv
    w = init_w(seed, width)
    ema = w.copy()
    opt = AdamState.zeros(w)
    rng_b = np.random.default_rng(seed + 2000)
    batch_idx = [rng_b.integers(0, TRAIN, BATCH) for _ in range(updates)]
    gate_raw, gate_ema = None, None
    t0 = time.perf_counter()
    pre = spec.get("pre", 0)
    for step in range(updates):
        idx = batch_idx[step]
        if spec["mode"] == "pretrain_sin" and step < pre:
            _, g = loss_grad(x_tr[idx], y_sin_tr[idx], w, horizon, times_sin, iv_sin)
        else:
            _, g = loss_grad(x_tr[idx], y_tr[idx], w, horizon, times, iv_use)
        frac = step / max(1, updates - 1)
        lr = LR_LO + (LR_HI - LR_LO) * 0.5 * (1.0 + math.cos(math.pi * frac))
        w = w * (1.0 - lr * WD)
        w, opt = adam_update(w, opt, g, lr=lr, clip=CLIP)
        ema = 0.99 * ema + 0.01 * w
        if (step + 1) % 1000 == 0 or step == 0:
            vr, _ = eval_nmse(x_val, w, y_val, iv, horizon, times)
            ve, _ = eval_nmse(x_val, ema, y_val, iv, horizon, times)
            if gate_raw is None and vr <= 0.01:
                gate_raw = step + 1
            if gate_ema is None and ve <= 0.01:
                gate_ema = step + 1
    wall = time.perf_counter() - t0
    row = {
        "arm": arm, "width": width, "seed": seed, "mode": spec["mode"],
        "horizon": horizon, "times_zero_based": json.dumps(spec["times"]),
        "updates": updates, "pretrain_sin_updates": pre,
        "params": width * width, "mac_per_example": horizon * width * width,
        "gate_raw_001": gate_raw, "gate_ema099_001": gate_ema,
        "wall_seconds": wall,
    }
    for tag, wv in (("raw", w), ("ema099", ema)):
        vmax, vper = eval_nmse(x_val, wv, y_val, iv, horizon, times)
        tmax, tper = eval_nmse(x_te, wv, y_te, iv, horizon, times)
        row[f"{tag}_val_max_nmse"] = vmax
        row[f"{tag}_test_max_nmse"] = tmax
        row[f"{tag}_test_per_output"] = json.dumps(tper)
        row[f"{tag}_pass_test_001"] = bool(tmax <= 0.01)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--widths", default="112,224")
    ap.add_argument("--seeds", default="9701,9702,9703,9704")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", default="nonpoly_curriculum_v1")
    args = ap.parse_args()
    arms = args.arms.split(",")
    widths = [int(x) for x in args.widths.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    jobs = [(a, w, s) for a in arms for w in widths for s in seeds]
    rows = []
    with Pool(args.workers) as pool:
        for row in pool.imap_unordered(run_one, jobs):
            rows.append(row)
            print(f"{row['arm']} N{row['width']} s{row['seed']}: raw={row['raw_test_max_nmse']:.4g} "
                  f"ema99={row['ema099_test_max_nmse']:.4g} raw_pass={row['raw_pass_test_001']} "
                  f"ema_pass={row['ema099_pass_test_001']} wall={row['wall_seconds']:.1f}s", flush=True)
    rows.sort(key=lambda r: (r["arm"], r["width"], r["seed"]))
    with open(HERE / f"arc_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for arm in arms:
        summary[arm] = {}
        for width in widths:
            rs = [r for r in rows if r["arm"] == arm and r["width"] == width]
            spec = ARMS[arm]
            c = {"n": len(rs), "horizon": spec["horizon"], "times": spec["times"],
                 "updates": spec["updates"], "mode": spec["mode"],
                 "params": width * width, "mac_per_example": spec["horizon"] * width * width,
                 "inference_mac_ratio_vs_h6": spec["horizon"] / 6.0,
                 "training_update_ratio_vs_h6": spec["updates"] / 6000.0}
            for tag in ("raw", "ema099"):
                vals = [r[f"{tag}_test_max_nmse"] for r in rs]
                per = [json.loads(r[f"{tag}_test_per_output"]) for r in rs]
                c[tag] = {
                    "median_test_max_nmse": float(np.median(vals)),
                    "min_test": float(np.min(vals)), "max_test": float(np.max(vals)),
                    "pass_test_001": sum(r[f"{tag}_pass_test_001"] for r in rs),
                    "paired_wins_vs_raw": sum(r[f"{tag}_test_max_nmse"] < r["raw_test_max_nmse"] for r in rs),
                    "median_per_output": [float(x) for x in np.median(per, axis=0)],
                }
            summary[arm][str(width)] = c
    out = {
        "study": "arc_nonpoly_curriculum_v1",
        "description": "Original ARC h6 nonpoly baseline vs sin-pretraining curriculum, sin upweighting, 12k updates, and h8/h10 time schedules; raw vs EMA99.",
        "arms": arms, "widths": widths, "seeds": seeds, "data_seed": DATA_SEED,
        "summary": summary,
        "limits": "Derived optimization/horizon pilot; synthetic 2-input targets, 4 seeds, CPU FP64; inference MAC ratio counted; no architecture/frontier claim.",
    }
    (HERE / f"arc_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
