"""Pilot v2: harder PS02 task groups + fine checkpoints for input-side IO time evolution.

Same fixed Original ARC dynamics/core as pilot v1 (arc/core.py unchanged):
clamp raw input coords 0..2 for the first D updates vs D=0 one-shot placement.
Adds task groups common/heterogeneous from PS02 and checkpoint evaluation every
`checkpoint_every` updates to measure acquisition speed and seed robustness.
Derived input-delivery pilot only; NOT Original ARC evidence beyond the IO variant.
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
from arc.core import activation, adam_update, loss_grad, AdamState  # noqa: E402

WIDTH = 28
HORIZON = 8
LR = 0.003
CLIP = 1.0
BATCH = 32
TRAIN, VAL, TEST = 2048, 512, 2048
TIMES = np.array([1, 3, 5])  # zero-based columns -> t=2,4,6
GROUPS = {
    "independent": ["u2", "v2", "w2"],
    "common": ["half_uv_square", "uv", "u2+v2"],
    "heterogeneous": ["u2", "uv", "u4"],
}


def draw(seed, width=WIDTH):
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


def init_w(seed, width=WIDTH):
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
    group, clamp_steps, seed, updates, ckpt_every = job
    kinds = GROUPS[group]
    splits = draw(seed, WIDTH)
    x_tr, u_tr, v_tr, w_tr = splits["train"]
    y_tr = np.stack([val_for(k, u_tr, v_tr, w_tr) for k in kinds], axis=1)
    var = np.array([float(np.var(y_tr[:, k])) for k in range(3)])
    iv = 1.0 / var
    w = init_w(seed, WIDTH)
    grad_diff = None
    if clamp_steps == 0 and seed == 9801:
        idx0 = np.arange(0, 32)
        _, g0 = loss_grad_clamp(x_tr[idx0], y_tr[idx0], w, HORIZON, TIMES, iv, 0)
        _, g_ref = loss_grad(x_tr[idx0], y_tr[idx0], w, HORIZON, TIMES, iv)
        grad_diff = float(np.max(np.abs(g0 - g_ref)))
    opt = AdamState.zeros(w)
    rng_b = np.random.default_rng(seed + 2000)
    batch_idx = [rng_b.integers(0, TRAIN, BATCH) for _ in range(updates)]
    x_val, u_val, v_val, w_val = splits["val"]
    y_val = np.stack([val_for(k, u_val, v_val, w_val) for k in kinds], axis=1)
    curve = []
    gate_001 = None
    gate_01 = None
    t0 = time.perf_counter()
    for step in range(updates):
        idx = batch_idx[step]
        _, g = loss_grad_clamp(x_tr[idx], y_tr[idx], w, HORIZON, TIMES, iv, clamp_steps)
        w, opt = adam_update(w, opt, g, lr=LR, clip=CLIP)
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
        "group": group, "clamp_steps": clamp_steps, "seed": seed,
        "width": WIDTH, "horizon": HORIZON, "updates": updates,
        "lr": LR, "checkpoint_every": ckpt_every,
        "val_max_nmse_final": float(max(vn_final)),
        "test_max_nmse": float(max(tn)),
        "test_nmse_per_time": json.dumps([float(v) for v in tn]),
        "first_val_gate_001": gate_001,
        "first_val_gate_01": gate_01,
        "pass_val_001": bool(max(vn_final) <= 0.01),
        "pass_test_001": bool(max(tn) <= 0.01),
        "wall_seconds": wall,
        "grad_check_D0_max_diff": grad_diff,
    }
    return row, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="common,heterogeneous")
    ap.add_argument("--clamps", default="0,2,4,6,8")
    ap.add_argument("--seeds", default="9801,9802,9803,9804,9805,9806,9807,9808")
    ap.add_argument("--updates", type=int, default=6000)
    ap.add_argument("--checkpoint-every", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="v2")
    args = ap.parse_args()
    groups = args.groups.split(",")
    clamps = [int(x) for x in args.clamps.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    jobs = [(g, d, s, args.updates, args.checkpoint_every)
            for g in groups for d in clamps for s in seeds]
    rows, curves = [], []
    with Pool(args.workers) as pool:
        for row, curve in pool.imap_unordered(run_one, jobs):
            rows.append(row)
            curves.append({"group": row["group"], "clamp_steps": row["clamp_steps"],
                           "seed": row["seed"], "curve": curve})
            print(f"{row['group']} D{row['clamp_steps']} s{row['seed']}: "
                  f"val={row['val_max_nmse_final']:.4g} test={row['test_max_nmse']:.4g} "
                  f"gate01={row['first_val_gate_01']} wall={row['wall_seconds']:.1f}s",
                  flush=True)
    rows.sort(key=lambda r: (r["group"], r["clamp_steps"], r["seed"]))
    with open(HERE / f"io_time_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for g in groups:
        summary[g] = {}
        base_by_seed = {int(r["seed"]): float(r["test_max_nmse"])
                        for r in rows if r["group"] == g and int(r["clamp_steps"]) == 0}
        for d in clamps:
            rs = [r for r in rows if r["group"] == g and int(r["clamp_steps"]) == d]
            gates01 = [r["first_val_gate_001"] for r in rs if r["first_val_gate_001"] is not None]
            gates1 = [r["first_val_gate_01"] for r in rs if r["first_val_gate_01"] is not None]
            wins = sum(1 for r in rs
                       if int(r["seed"]) in base_by_seed
                       and float(r["test_max_nmse"]) < base_by_seed[int(r["seed"])])
            summary[g][f"D{d}"] = {
                "n": len(rs),
                "pass_val_001": sum(r["pass_val_001"] for r in rs),
                "pass_test_001": sum(r["pass_test_001"] for r in rs),
                "median_val_max_nmse": float(np.median([float(r["val_max_nmse_final"]) for r in rs])),
                "median_test_max_nmse": float(np.median([float(r["test_max_nmse"]) for r in rs])),
                "gate_001_median": float(np.median(gates01)) if gates01 else None,
                "gate_001_reached": len(gates01),
                "gate_01_median": float(np.median(gates1)) if gates1 else None,
                "gate_01_reached": len(gates1),
                "paired_test_wins_vs_D0": int(wins),
                "median_wall_seconds": float(np.median([float(r["wall_seconds"]) for r in rs])),
            }
    out = {
        "study": "io_time_evolution_pilot_v2",
        "description": "Harder PS02 groups with fine checkpoints; input coords 0..2 clamped for first D updates vs D=0 one-shot; Original ARC core unchanged.",
        "updates": args.updates, "checkpoint_every": args.checkpoint_every,
        "groups": groups, "clamps": clamps, "seeds": seeds,
        "summary": summary,
        "limits": "Derived input-delivery pilot only; width28, three synthetic task families, CPU NumPy; clamped input is not in frozen arc/core.py.",
    }
    (HERE / f"io_time_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (HERE / f"io_time_{args.tag}_curves.json").write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
