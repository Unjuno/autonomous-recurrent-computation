"""Fixed Original ARC scaling pilot: widths 28/56/112, horizon16, two task groups.

Uses arc/core.py unchanged (single dense W, fixed bounded activation, fixed
differential readout 12/13, one-shot initial input). Inputs u,v,w ~ U[-0.4,0.4]
at coords 0..2; outputs at columns 3,7,11 (t=4,8,12):
  common_long:        0.5(u+v)^2, uv, u^2+v^2
  heterogeneous_long: u^2, uv, u^4
Train2048/val512/test2048 unique examples, batch32 FP64, AdamW wd0.01 + cosine
lr3e-3->3e-4, 6000 updates, 3 seeds per cell. Derived benchmark pilot only.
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

HORIZON = 16
TIMES = np.array([3, 7, 11])
LR_HI, LR_LO, WD = 0.003, 0.0003, 0.01
CLIP = 1.0
BATCH = 32
TRAIN, VAL, TEST = 2048, 512, 2048
GROUPS = {
    "common_long": ["half_uv_square", "uv", "u2+v2"],
    "heterogeneous_long": ["u2", "uv", "u4"],
}


def draw(seed, width):
    rng = np.random.default_rng(seed)
    n = TRAIN + VAL + TEST
    xyz = rng.uniform(-0.4, 0.4, (n, 3))
    out = {}
    i = 0
    for name, m in (("train", TRAIN), ("val", VAL), ("test", TEST)):
        v = xyz[i:i + m]
        x = np.zeros((m, width))
        x[:, :3] = v
        out[name] = (x, v[:, 0], v[:, 1], v[:, 2])
        i += m
    return out


def val_for(kind, u, v, w):
    if kind == "u2": return u * u
    if kind == "uv": return u * v
    if kind == "half_uv_square": return 0.5 * (u + v) ** 2
    if kind == "u2+v2": return u * u + v * v
    if kind == "u4": return u ** 4
    raise ValueError(kind)


def init_w(seed, width):
    rng = np.random.default_rng(seed + 1000)
    return rng.normal(size=(width, width)) / np.sqrt(width)


def eval_nmse(x, w, y, var):
    out = rollout(x, w, HORIZON)
    return [float(np.mean((out[:, c] - y[:, k]) ** 2)) / var[k]
            for k, c in enumerate(TIMES)]


def run_one(job):
    group, width, seed, updates, ckpt_every = job
    kinds = GROUPS[group]
    sp = draw(seed, width)
    x_tr, u_tr, v_tr, w_tr = sp["train"]
    y_tr = np.stack([val_for(k, u_tr, v_tr, w_tr) for k in kinds], axis=1)
    var = np.array([float(np.var(y_tr[:, k])) for k in range(3)])
    var = np.where(var > 0, var, 1.0)
    iv = 1.0 / var
    w = init_w(seed, width)
    opt = AdamState.zeros(w)
    rng_b = np.random.default_rng(seed + 2000)
    batch_idx = [rng_b.integers(0, TRAIN, BATCH) for _ in range(updates)]
    x_val, u_val, v_val, w_val = sp["val"]
    y_val = np.stack([val_for(k, u_val, v_val, w_val) for k in kinds], axis=1)
    curve = []
    gate001, gate01 = None, None
    t0 = time.perf_counter()
    for step in range(updates):
        idx = batch_idx[step]
        _, g = loss_grad(x_tr[idx], y_tr[idx], w, HORIZON, TIMES, iv)
        frac = step / max(1, updates - 1)
        lr = LR_LO + (LR_HI - LR_LO) * 0.5 * (1.0 + math.cos(math.pi * frac))
        w = w * (1.0 - lr * WD)
        w, opt = adam_update(w, opt, g, lr=lr, clip=CLIP)
        if (step + 1) % ckpt_every == 0 or step == 0:
            vn = eval_nmse(x_val, w, y_val, var)
            vmax = max(vn)
            curve.append([step + 1, vmax])
            if gate001 is None and vmax <= 0.01:
                gate001 = step + 1
            if gate01 is None and vmax <= 0.1:
                gate01 = step + 1
    wall = time.perf_counter() - t0
    x_te, u_te, v_te, w_te = sp["test"]
    y_te = np.stack([val_for(k, u_te, v_te, w_te) for k in kinds], axis=1)
    tn = eval_nmse(x_te, w, y_te, var)
    vn_final = eval_nmse(x_val, w, y_val, var)
    return {
        "group": group, "width": width, "seed": seed, "horizon": HORIZON,
        "updates": updates, "lr": LR_HI, "lr_min": LR_LO, "wd": WD,
        "params": width * width, "mac_per_example": HORIZON * width * width,
        "val_max_nmse_final": float(max(vn_final)),
        "test_max_nmse": float(max(tn)),
        "test_nmse_per_time": json.dumps([float(v) for v in tn]),
        "first_val_gate_001": gate001, "first_val_gate_01": gate01,
        "pass_val_001": bool(max(vn_final) <= 0.01),
        "pass_test_001": bool(max(tn) <= 0.01),
        "wall_seconds": wall,
    }, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="28,56,112")
    ap.add_argument("--groups", default="common_long,heterogeneous_long")
    ap.add_argument("--seeds", default="9801,9802,9803")
    ap.add_argument("--updates", type=int, default=6000)
    ap.add_argument("--checkpoint-every", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="scale_v1")
    args = ap.parse_args()
    widths = [int(x) for x in args.widths.split(",")]
    groups = args.groups.split(",")
    seeds = [int(x) for x in args.seeds.split(",")]
    jobs = [(g, w, s, args.updates, args.checkpoint_every)
            for g in groups for w in widths for s in seeds]
    rows, curves = [], []
    with Pool(args.workers) as pool:
        for row, curve in pool.imap_unordered(run_one, jobs):
            rows.append(row)
            curves.append({"group": row["group"], "width": row["width"],
                           "seed": row["seed"], "curve": curve})
            print(f"{row['group']} N{row['width']} s{row['seed']}: "
                  f"val={row['val_max_nmse_final']:.4g} test={row['test_max_nmse']:.4g} "
                  f"gate01={row['first_val_gate_01']} wall={row['wall_seconds']:.1f}s",
                  flush=True)
    rows.sort(key=lambda r: (r["group"], r["width"], r["seed"]))
    with open(HERE / f"arc_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for g in groups:
        summary[g] = {}
        for w in widths:
            rs = [r for r in rows if r["group"] == g and int(r["width"]) == w]
            gates001 = [r["first_val_gate_001"] for r in rs if r["first_val_gate_001"] is not None]
            gates01 = [r["first_val_gate_01"] for r in rs if r["first_val_gate_01"] is not None]
            summary[g][str(w)] = {
                "n": len(rs), "params": w * w, "mac_per_example": HORIZON * w * w,
                "pass_val_001": sum(r["pass_val_001"] for r in rs),
                "pass_test_001": sum(r["pass_test_001"] for r in rs),
                "median_val_max_nmse": float(np.median([r["val_max_nmse_final"] for r in rs])),
                "median_test_max_nmse": float(np.median([r["test_max_nmse"] for r in rs])),
                "gate_001_median": float(np.median(gates001)) if gates001 else None,
                "gate_01_median": float(np.median(gates01)) if gates01 else None,
                "median_wall_seconds": float(np.median([r["wall_seconds"] for r in rs])),
            }
    out = {
        "study": "arc_scale_pilot_v1", "description": "Fixed Original ARC scaling width28/56/112, horizon16, two task groups, AdamW+cosine 6000 updates, 3 seeds.",
        "widths": widths, "groups": groups, "seeds": seeds,
        "updates": args.updates, "horizon": HORIZON, "times_zero_based": TIMES.tolist(),
        "summary": summary,
        "limits": "Derived scaling pilot only; synthetic scalar tasks, CPU NumPy, 3 seeds, fixed AdamW+cosine recipe; not frontier/language claim.",
    }
    (HERE / f"arc_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (HERE / f"arc_{args.tag}_curves.json").write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
