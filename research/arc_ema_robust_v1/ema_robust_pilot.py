"""Fixed Original ARC multi-family scaling + weight-averaging learning rules.

Pure Original ARC (arc/core.py unchanged): one-shot u,v in coords0,1; horizon6;
outputs at zero-based columns 1,3,5 (internal updates 2,4,6); fixed readout.
Four task families (polynomial, nonpolynomial, recurrent, mixed) from the
ARC-AOS H03 protocol; widths 56/112/224; 8 fresh model seeds 9701-9708; 6000
AdamW updates (wd0.01 + cosine lr3e-3->3e-4, clip1, batch32, FP64).

From each single training trajectory we evaluate four inference weight rules
(no extra inference cost or parameters):
  raw      final AdamW iterate
  ema099    exponential moving average decay 0.99
  ema995    exponential moving average decay 0.995
  swa      uniform average of the last 1500 iterates (updates 4501..6000)
This is a derived optimization pilot; architecture fixed.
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

HORIZON = 6
TIMES = np.array([1, 3, 5])
LR_HI, LR_LO, WD = 0.003, 0.0003, 0.01
CLIP = 1.0
BATCH = 32
TRAIN, VAL, TEST = 2048, 512, 2048
FAMILIES = ("polynomial", "nonpolynomial", "recurrent", "mixed")


def family_targets(raw, family):
    u, v = raw[:, 0], raw[:, 1]
    old, current = 0.5 * v, 0.5 * u
    values = []
    for _ in range(6):
        nxt = 0.7 * current + 0.2 * old + 0.2 * current * old
        old, current = current, nxt
        values.append(current)
    if family == "polynomial":
        out = [0.5 * u * u, 0.5 * u * v, 0.5 * u * u * u]
    elif family == "nonpolynomial":
        out = [0.5 * np.sin(np.pi * u), 0.5 * np.abs(v), 0.5 * u / (1.0 + v * v)]
    elif family == "recurrent":
        out = [values[1], values[3], values[5]]
    elif family == "mixed":
        out = [0.5 * u * u, 0.5 * np.sin(np.pi * u), values[5]]
    else:
        raise ValueError(family)
    return np.column_stack(out)


def draw(seed, width):
    rng = np.random.default_rng(seed)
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


def eval_nmse(x, w, y, iv):
    out = rollout(x, w, HORIZON)[:, TIMES]
    per = np.mean((out - y) ** 2, axis=0) * iv
    return float(np.max(per)), [float(v) for v in per]


def run_one(job):
    width, family, seed, updates, tail = job
    sp = draw(seed, width)
    x_tr, raw_tr = sp["train"]
    x_val, raw_val = sp["val"]
    x_te, raw_te = sp["test"]
    y_tr = family_targets(raw_tr, family)
    y_val = family_targets(raw_val, family)
    y_te = family_targets(raw_te, family)
    var = np.var(y_tr, axis=0)
    var = np.where(var > 0, var, 1.0)
    iv = 1.0 / var
    w = init_w(seed, width)
    opt = AdamState.zeros(w)
    ema99 = w.copy()
    ema995 = w.copy()
    swa_sum = np.zeros_like(w)
    swa_n = 0
    rng_b = np.random.default_rng(seed + 2000)
    batch_idx = [rng_b.integers(0, TRAIN, BATCH) for _ in range(updates)]
    raw_curve, ema_curve = [], []
    gate_raw, gate_ema = None, None
    t0 = time.perf_counter()
    for step in range(updates):
        idx = batch_idx[step]
        _, g = loss_grad(x_tr[idx], y_tr[idx], w, HORIZON, TIMES, iv)
        frac = step / max(1, updates - 1)
        lr = LR_LO + (LR_HI - LR_LO) * 0.5 * (1.0 + math.cos(math.pi * frac))
        w = w * (1.0 - lr * WD)
        w, opt = adam_update(w, opt, g, lr=lr, clip=CLIP)
        ema99 = 0.99 * ema99 + 0.01 * w
        ema995 = 0.995 * ema995 + 0.005 * w
        if step >= updates - tail:
            swa_sum += w
            swa_n += 1
        if (step + 1) % 1000 == 0 or step == 0:
            vr, _ = eval_nmse(x_val, w, y_val, iv)
            ve, _ = eval_nmse(x_val, ema99, y_val, iv)
            raw_curve.append([step + 1, vr])
            ema_curve.append([step + 1, ve])
            if gate_raw is None and vr <= 0.01:
                gate_raw = step + 1
            if gate_ema is None and ve <= 0.01:
                gate_ema = step + 1
    wall = time.perf_counter() - t0
    swa = swa_sum / max(1, swa_n)
    variants = {"raw": w, "ema099": ema99, "ema995": ema995, "swa": swa}
    row = {
        "width": width, "family": family, "seed": seed, "horizon": HORIZON,
        "times_zero_based": json.dumps(TIMES.tolist()), "updates": updates,
        "tail_average": tail, "params": width * width,
        "mac_per_example": HORIZON * width * width,
        "gate_raw_001": gate_raw, "gate_ema099_001": gate_ema,
        "wall_seconds": wall,
    }
    for name, wv in variants.items():
        vmax, vper = eval_nmse(x_val, wv, y_val, iv)
        tmax, tper = eval_nmse(x_te, wv, y_te, iv)
        row[f"{name}_val_max_nmse"] = vmax
        row[f"{name}_test_max_nmse"] = tmax
        row[f"{name}_test_per_output"] = json.dumps(tper)
        row[f"{name}_pass_test_001"] = bool(tmax <= 0.01)
    return row, raw_curve, ema_curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="56,112")
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--seeds", default="9801,9802,9803")
    ap.add_argument("--updates", type=int, default=6000)
    ap.add_argument("--tail", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", default="ema_robust_v1")
    args = ap.parse_args()
    widths = [int(x) for x in args.widths.split(",")]
    families = args.families.split(",")
    seeds = [int(x) for x in args.seeds.split(",")]
    jobs = [(w, f, s, args.updates, args.tail)
            for f in families for w in widths for s in seeds]
    rows, curves = [], []
    with Pool(args.workers) as pool:
        for row, rc, ec in pool.imap_unordered(run_one, jobs):
            rows.append(row)
            curves.append({"width": row["width"], "family": row["family"], "seed": row["seed"],
                           "raw_curve": rc, "ema099_curve": ec})
            print(f"{row['family']} N{row['width']} s{row['seed']}: "
                  f"raw={row['raw_test_max_nmse']:.4g} ema99={row['ema099_test_max_nmse']:.4g} "
                  f"ema995={row['ema995_test_max_nmse']:.4g} swa={row['swa_test_max_nmse']:.4g} "
                  f"wall={row['wall_seconds']:.1f}s", flush=True)
    rows.sort(key=lambda r: (r["family"], r["width"], r["seed"]))
    with open(HERE / f"arc_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    variants = ("raw", "ema099", "ema995", "swa")
    summary = {}
    for fam in families:
        summary[fam] = {}
        for w in widths:
            rs = [r for r in rows if r["family"] == fam and r["width"] == w]
            cell = {"n": len(rs), "params": w * w, "mac_per_example": HORIZON * w * w}
            for v in variants:
                vals = [r[f"{v}_test_max_nmse"] for r in rs]
                vvals = [r[f"{v}_val_max_nmse"] for r in rs]
                cell[v] = {
                    "median_test_max_nmse": float(np.median(vals)),
                    "median_val_max_nmse": float(np.median(vvals)),
                    "min_test": float(np.min(vals)), "max_test": float(np.max(vals)),
                    "pass_test_001": sum(r[f"{v}_pass_test_001"] for r in rs),
                    "paired_wins_vs_raw": sum(r[f"{v}_test_max_nmse"] < r["raw_test_max_nmse"] for r in rs),
                }
            summary[fam][str(w)] = cell
    out = {
        "study": "arc_multifamily_ema_pilot_v1",
        "description": f"Fixed Original ARC on four H03 task families, widths {widths}, {len(seeds)} seeds, 6000 AdamW+cosine updates; paired comparison of raw, EMA(0.99), EMA(0.995), and last-1500 SWA weights from each trajectory.",
        "families": families, "widths": widths, "seeds": seeds,
        "updates": args.updates, "tail_average": args.tail,
        "summary": summary,
        "limits": f"Derived optimization pilot; synthetic 2-input/3-output tasks, {len(seeds)} seeds, widths {widths}, CPU FP64; weight averaging adds training memory/compute but no inference parameters or MAC; no architecture/frontier claim.",
    }
    (HERE / f"arc_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (HERE / f"arc_{args.tag}_curves.json").write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
