"""Targeted diagnosis/rescue pilot for the nonpolynomial family failure.

Committed multifamily pilot showed the failure is isolated to output0
(0.5*sin(pi*u)); abs(v) and u/(1+v^2) pass. This pilot tests:
  - single-output sin task at widths 112/224 (h6, time1);
  - single-output sin at later depth (h12, time11);
  - single-output sin with 12,000 updates (w112 h6);
  - nonpoly at h12 (outputs at times 3,7,11);
  - nonpoly with sin moved to output2/time5 (sin_last) at h6.
Pure Original ARC (arc/core.py unchanged); same AdamW wd0.01 + cosine
lr3e-3->3e-4, clip1, batch32, FP64, 2048/512/2048 split, fixed data seed
9700, model seeds 9701-9704. Same-trajectory raw vs EMA0.99.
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


def targets(raw, kind):
    u, v = raw[:, 0], raw[:, 1]
    sin_t = 0.5 * np.sin(np.pi * u)
    abs_t = 0.5 * np.abs(v)
    rat_t = 0.5 * u / (1.0 + v * v)
    if kind == "sin":
        return np.column_stack([sin_t]), ["sin"]
    if kind == "nonpoly":
        return np.column_stack([sin_t, abs_t, rat_t]), ["sin", "abs", "rational"]
    if kind == "sin_last":
        return np.column_stack([abs_t, rat_t, sin_t]), ["abs", "rational", "sin"]
    raise ValueError(kind)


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
    cfg, width, horizon, times_list, kind, updates, seed = job
    times = np.array(times_list, dtype=int)
    sp = draw(width)
    x_tr, raw_tr = sp["train"]
    x_val, raw_val = sp["val"]
    x_te, raw_te = sp["test"]
    y_tr, names = targets(raw_tr, kind)
    y_val, _ = targets(raw_val, kind)
    y_te, _ = targets(raw_te, kind)
    var = np.var(y_tr, axis=0)
    var = np.where(var > 0, var, 1.0)
    iv = 1.0 / var
    w = init_w(seed, width)
    ema = w.copy()
    opt = AdamState.zeros(w)
    rng_b = np.random.default_rng(seed + 2000)
    batch_idx = [rng_b.integers(0, TRAIN, BATCH) for _ in range(updates)]
    gate_raw, gate_ema = None, None
    t0 = time.perf_counter()
    for step in range(updates):
        idx = batch_idx[step]
        _, g = loss_grad(x_tr[idx], y_tr[idx], w, horizon, times, iv)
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
        "config": cfg, "kind": kind, "width": width, "horizon": horizon,
        "times_zero_based": json.dumps(times_list), "target_names": json.dumps(names),
        "updates": updates, "seed": seed, "params": width * width,
        "mac_per_example": horizon * width * width,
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


def configs():
    out = []
    for w in (112, 224):
        out.append((f"sin_h6_w{w}", w, 6, [1], "sin", 6000))
        out.append((f"sin_h12_w{w}", w, 12, [11], "sin", 6000))
        out.append((f"nonpoly_h12_w{w}", w, 12, [3, 7, 11], "nonpoly", 6000))
        out.append((f"sin_last_w{w}", w, 6, [1, 3, 5], "sin_last", 6000))
    out.append(("sin_h6_12k_w112", 112, 6, [1], "sin", 12000))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="9701,9702,9703,9704")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--tag", default="nonpoly_rescue_v1")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    jobs = []
    for cfg, w, h, times, kind, updates in configs():
        for seed in seeds:
            jobs.append((cfg, w, h, times, kind, updates, seed))
    rows = []
    with Pool(args.workers) as pool:
        for row in pool.imap_unordered(run_one, jobs):
            rows.append(row)
            print(f"{row['config']} s{row['seed']}: raw={row['raw_test_max_nmse']:.4g} "
                  f"ema99={row['ema099_test_max_nmse']:.4g} raw_per={row['raw_test_per_output']} "
                  f"ema_per={row['ema099_test_per_output']} wall={row['wall_seconds']:.1f}s",
                  flush=True)
    rows.sort(key=lambda r: (r["config"], r["seed"]))
    with open(HERE / f"arc_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for cfg, w, h, times, kind, updates in configs():
        rs = [r for r in rows if r["config"] == cfg]
        c = {"n": len(rs), "kind": kind, "width": w, "horizon": h,
             "times_zero_based": times, "updates": updates,
             "params": w * w, "mac_per_example": h * w * w}
        for tag in ("raw", "ema099"):
            vals = [r[f"{tag}_test_max_nmse"] for r in rs]
            c[tag] = {
                "median_test_max_nmse": float(np.median(vals)),
                "min_test": float(np.min(vals)), "max_test": float(np.max(vals)),
                "pass_test_001": sum(r[f"{tag}_pass_test_001"] for r in rs),
                "paired_wins_vs_raw": sum(r[f"{tag}_test_max_nmse"] < r["raw_test_max_nmse"] for r in rs),
            }
            if kind != "sin":
                per = [json.loads(r[f"{tag}_test_per_output"]) for r in rs]
                c[tag]["median_per_output"] = [float(x) for x in np.median(per, axis=0)]
        summary[cfg] = c
    out = {
        "study": "arc_nonpoly_rescue_v1",
        "description": "Targeted nonpolynomial failure decomposition/rescue: sin isolated, wider width224, later output depth h12, 12k updates, and sin_last port swap; raw vs EMA0.99.",
        "seeds": seeds, "data_seed": DATA_SEED, "summary": summary,
        "limits": "Derived rescue pilot; 2-input synthetic targets, FP64 CPU, 4 seeds, fixed AdamW+cosine recipe; no architecture change; no frontier claim.",
    }
    (HERE / f"arc_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
