"""Pilot v3: clamp-D2 input time evolution across widths and training recipes.

Fixed Original ARC core (arc/core.py unchanged: single dense W, fixed activation,
fixed readout coords12,13). Task groups from PS02 (common/heterogeneous), width
in {14,28,56}, horizon8, inputs coords0..2, train2048/val512/test2048, batch32,
FP64, 8 seeds, 6000 updates, checkpoint every 250.
Arms: D=0 one-shot vs D=2 input coords clamped for first 2 updates.
Recipes: adam_const (Adam lr3e-3 constant, same as pilot_v2) or
         adamw_cosine (AdamW wd0.01, cosine lr3e-3->3e-4).
Derived input-delivery pilot; NOT Original ARC evidence beyond IO variant.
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
from arc.core import activation, adam_update, AdamState  # noqa: E402

HORIZON = 8
LR = 0.003
LR_MIN = 0.0003
CLIP = 1.0
BATCH = 32
TRAIN, VAL, TEST = 2048, 512, 2048
TIMES = np.array([1, 3, 5])
GROUPS = {
    "common": ["half_uv_square", "uv", "u2+v2"],
    "heterogeneous": ["u2", "uv", "u4"],
}


def draw(seed, width):
    rng = np.random.default_rng(seed)
    n = TRAIN + VAL + TEST
    xyz = rng.uniform(-0.5, 0.5, (n, 3))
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
    if kind == "v2": return v * v
    if kind == "w2": return w * w
    if kind == "uv": return u * v
    if kind == "half_uv_square": return 0.5 * (u + v) ** 2
    if kind == "u2+v2": return u * u + v * v
    if kind == "u4": return u ** 4
    raise ValueError(kind)


def init_w(seed, width):
    rng = np.random.default_rng(seed + 1000)
    return rng.normal(size=(width, width)) / np.sqrt(width)


def rollout_clamp(x, w, steps, clamp_steps):
    h = x.copy()
    hs = [h]
    ds = []
    ps = []
    for j in range(steps):
        z = h @ w.T
        hraw, d = activation(z)
        if j < clamp_steps:
            hraw[:, :3] = x[:, :3]
        h = hraw
        hs.append(h)
        ds.append(d)
        ps.append((h[:, 12] - h[:, 13]) / np.sqrt(2.0))
    return np.stack(ps, axis=1), hs, ds


def loss_grad_clamp(x, y, w, steps, times, iv, clamp_steps):
    times = np.asarray(times, dtype=int)
    iv = np.asarray(iv, dtype=float)
    y = np.asarray(y, dtype=float)
    pred, hs, ds = rollout_clamp(x, w, steps, clamp_steps)
    e = pred[:, times] - y
    loss = float(np.mean(e ** 2 * iv[None, :]))
    direct = np.zeros_like(pred)
    direct[:, times] = 2.0 * e * iv[None, :] / (len(x) * len(times) * np.sqrt(2.0))
    g = np.zeros_like(w)
    adj = np.zeros_like(x)
    for j in range(steps - 1, -1, -1):
        adj[:, 12] += direct[:, j]
        adj[:, 13] -= direct[:, j]
        if j < clamp_steps:
            adj = adj.copy()
            adj[:, :3] = 0.0
        dz = adj * ds[j]
        g += dz.T @ hs[j]
        adj = dz @ w
    return loss, g


def eval_nmse(x, w, steps, targets, var, clamp_steps):
    pred, _, _ = rollout_clamp(x, w, steps, clamp_steps)
    return [float(np.mean((pred[:, c] - targets[:, k]) ** 2)) / var[k]
            for k, c in enumerate(TIMES)]


def run_one(job):
    group, width, clamp_steps, seed, updates, ckpt_every, recipe = job
    kinds = GROUPS[group]
    splits = draw(seed, width)
    x_tr, u_tr, v_tr, w_tr = splits["train"]
    y_tr = np.stack([val_for(k, u_tr, v_tr, w_tr) for k in kinds], axis=1)
    var = np.array([float(np.var(y_tr[:, k])) for k in range(3)])
    iv = 1.0 / var
    w = init_w(seed, width)
    opt = AdamState.zeros(w)
    rng_b = np.random.default_rng(seed + 2000)
    batch_idx = [rng_b.integers(0, TRAIN, BATCH) for _ in range(updates)]
    x_val, u_val, v_val, w_val = splits["val"]
    y_val = np.stack([val_for(k, u_val, v_val, w_val) for k in kinds], axis=1)
    gate_001, gate_01 = None, None
    curve = []
    t0 = time.perf_counter()
    for step in range(updates):
        idx = batch_idx[step]
        _, g = loss_grad_clamp(x_tr[idx], y_tr[idx], w, HORIZON, TIMES, iv, clamp_steps)
        if recipe == "adam_const":
            lr_step = LR
        else:
            frac = step / max(1, updates - 1)
            lr_step = LR_MIN + (LR - LR_MIN) * 0.5 * (1.0 + math.cos(math.pi * frac))
            w = w * (1.0 - lr_step * 0.01)
        w, opt = adam_update(w, opt, g, lr=lr_step, clip=CLIP)
        if (step + 1) % ckpt_every == 0 or step == 0:
            vn = eval_nmse(x_val, w, HORIZON, y_val, var, clamp_steps)
            vmax = max(vn)
            curve.append([step + 1, vmax])
            if gate_001 is None and vmax <= 0.01:
                gate_001 = step + 1
            if gate_01 is None and vmax <= 0.1:
                gate_01 = step + 1
    wall = time.perf_counter() - t0
    x_te, u_te, v_te, w_te = splits["test"]
    y_te = np.stack([val_for(k, u_te, v_te, w_te) for k in kinds], axis=1)
    tn = eval_nmse(x_te, w, HORIZON, y_te, var, clamp_steps)
    vn_final = eval_nmse(x_val, w, HORIZON, y_val, var, clamp_steps)
    row = {
        "recipe": recipe, "group": group, "width": width, "clamp_steps": clamp_steps,
        "seed": seed, "updates": updates, "horizon": HORIZON, "lr": LR,
        "checkpoint_every": ckpt_every,
        "val_max_nmse_final": float(max(vn_final)),
        "test_max_nmse": float(max(tn)),
        "test_nmse_per_time": json.dumps([float(v) for v in tn]),
        "first_val_gate_001": gate_001,
        "first_val_gate_01": gate_01,
        "pass_val_001": bool(max(vn_final) <= 0.01),
        "pass_test_001": bool(max(tn) <= 0.01),
        "wall_seconds": wall,
    }
    return row, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipes", default="adam_const")
    ap.add_argument("--widths", default="14,56")
    ap.add_argument("--groups", default="common,heterogeneous")
    ap.add_argument("--clamps", default="0,2")
    ap.add_argument("--seeds", default="9801,9802,9803,9804,9805,9806,9807,9808")
    ap.add_argument("--updates", type=int, default=6000)
    ap.add_argument("--checkpoint-every", type=int, default=250)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="v3")
    args = ap.parse_args()
    recipes = args.recipes.split(",")
    widths = [int(x) for x in args.widths.split(",")]
    groups = args.groups.split(",")
    clamps = [int(x) for x in args.clamps.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    jobs = [(g, w, d, s, args.updates, args.checkpoint_every, r)
            for r in recipes for g in groups for w in widths for d in clamps for s in seeds]
    rows, curves = [], []
    with Pool(args.workers) as pool:
        for row, curve in pool.imap_unordered(run_one, jobs):
            rows.append(row)
            curves.append({"recipe": row["recipe"], "group": row["group"],
                           "width": row["width"], "clamp_steps": row["clamp_steps"],
                           "seed": row["seed"], "curve": curve})
            print(f"{row['recipe']} {row['group']} N{row['width']} D{row['clamp_steps']} "
                  f"s{row['seed']}: val={row['val_max_nmse_final']:.4g} "
                  f"test={row['test_max_nmse']:.4g} gate01={row['first_val_gate_01']}",
                  flush=True)
    rows.sort(key=lambda r: (r["recipe"], r["group"], r["width"], r["clamp_steps"], r["seed"]))
    with open(HERE / f"io_time_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for r in recipes:
        summary[r] = {}
        for g in groups:
            summary[r][g] = {}
            for w in widths:
                summary[r][g][str(w)] = {}
                base = {int(x["seed"]): float(x["test_max_nmse"]) for x in rows
                        if x["recipe"] == r and x["group"] == g and int(x["width"]) == w
                        and int(x["clamp_steps"]) == 0}
                for d in clamps:
                    rs = [x for x in rows if x["recipe"] == r and x["group"] == g
                          and int(x["width"]) == w and int(x["clamp_steps"]) == d]
                    g001 = [x["first_val_gate_001"] for x in rs if x["first_val_gate_001"] is not None]
                    g01 = [x["first_val_gate_01"] for x in rs if x["first_val_gate_01"] is not None]
                    summary[r][g][str(w)][f"D{d}"] = {
                        "n": len(rs),
                        "pass_val_001": sum(x["pass_val_001"] for x in rs),
                        "pass_test_001": sum(x["pass_test_001"] for x in rs),
                        "median_val_max_nmse": float(np.median([float(x["val_max_nmse_final"]) for x in rs])),
                        "median_test_max_nmse": float(np.median([float(x["test_max_nmse"]) for x in rs])),
                        "gate_001_median": float(np.median(g001)) if g001 else None,
                        "gate_01_median": float(np.median(g01)) if g01 else None,
                        "paired_wins_vs_D0": sum(
                            1 for x in rs if int(x["seed"]) in base and
                            float(x["test_max_nmse"]) < base[int(x["seed"])]),
                        "median_wall_seconds": float(np.median([float(x["wall_seconds"]) for x in rs])),
                    }
    out = {
        "study": "io_time_evolution_pilot_v3",
        "description": "Clamp-D2 input time evolution across widths14/56 and AdamW+cosine recipe; fixed Original ARC core.",
        "recipes": recipes, "widths": widths, "groups": groups, "clamps": clamps,
        "seeds": seeds, "updates": args.updates, "summary": summary,
        "limits": "Derived input-delivery pilot; CPU NumPy width<=56; clamped input IO variant not in frozen arc/core.py; no broad claim.",
    }
    (HERE / f"io_time_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (HERE / f"io_time_{args.tag}_curves.json").write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8")
    print("saved", args.tag)


if __name__ == "__main__":
    main()
