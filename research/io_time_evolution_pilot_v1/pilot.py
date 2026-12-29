"""Pilot: input-side IO time evolution vs one-shot fixed input placement.

Original ARC core is unchanged (single dense W, fixed bounded activation, fixed
readout coords 12/13, exact arc.core.activation). The ONLY difference across
arms is input-side delivery on the PS02 joint quadratic task (width 28,
horizon 8, targets u^2@t2, v^2@t4, w^2@t6):
  D=0: baseline one-shot input x placed in coords 0..2 at h0, never re-applied.
  D>0: input coords 0..2 are clamped to the raw input values for the first D
       update steps (input-side IO over time), while the other coordinates
       evolve under the same W and phi; after step D the trajectory is
       autonomous. Same W, same total updates/horizon, same readout.

This is a derived input-delivery pilot, NOT a change to arc/core.py and NOT
Original ARC evidence beyond the specified IO protocol.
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
UPDATES = 6000
TRAIN, VAL, TEST = 2048, 512, 2048
TARGET_TIMES = np.array([1, 3, 5])  # zero-based columns => t=2,4,6
INPUT_COORDS = slice(0, 3)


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


def init_w(seed, width=WIDTH):
    rng = np.random.default_rng(seed + 1000)
    return rng.normal(size=(width, width)) / np.sqrt(width)


def rollout_clamp(x, w, steps, clamp_steps):
    """Forward trajectory with input coords clamped for j < clamp_steps."""
    h = x.copy()
    hs = [h]
    ds = []
    ps = []
    for j in range(steps):
        z = h @ w.T
        hraw, d = activation(z)
        if j < clamp_steps:
            hraw[:, INPUT_COORDS] = x[:, INPUT_COORDS]
        h = hraw
        hs.append(h)
        ds.append(d)
        ps.append((h[:, 12] - h[:, 13]) / np.sqrt(2.0))
    return np.stack(ps, axis=1), hs, ds


def loss_grad_clamp(x, y, w, steps, times, iv, clamp_steps):
    """BPTT for clamped-input trajectory; D=0 matches arc.core.loss_grad."""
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
            adj[:, INPUT_COORDS] = 0.0
        dz = adj * ds[j]
        g += dz.T @ hs[j]
        adj = dz @ w
    return loss, g


def eval_nmse(x, w, steps, targets, var, clamp_steps):
    pred, _, _ = rollout_clamp(x, w, steps, clamp_steps)
    return [float(np.mean((pred[:, c] - targets[:, k]) ** 2)) / var[k]
            for k, c in enumerate(TARGET_TIMES)]


def run_one(job):
    clamp_steps, seed, updates = job
    splits = draw(seed, WIDTH)
    x_tr, u_tr, v_tr, w_tr = splits["train"]
    y_tr = np.stack([u_tr * u_tr, v_tr * v_tr, w_tr * w_tr], axis=1)
    var = np.array([float(np.var(y_tr[:, k])) for k in range(3)])
    iv = 1.0 / var
    w = init_w(seed, WIDTH)
    # correctness check of D=0 gradient against core.loss_grad
    grad_diff = None
    if clamp_steps == 0:
        idx0 = np.arange(0, 32)
        l0, g0 = loss_grad_clamp(x_tr[idx0], y_tr[idx0], w, HORIZON,
                                 TARGET_TIMES, iv, 0)
        l_ref, g_ref = loss_grad(x_tr[idx0], y_tr[idx0], w, HORIZON,
                                 TARGET_TIMES, iv)
        grad_diff = float(np.max(np.abs(g0 - g_ref)))
        loss_diff = abs(l0 - l_ref)
    opt = AdamState.zeros(w)
    rng_b = np.random.default_rng(seed + 2000)
    batch_idx = [rng_b.integers(0, TRAIN, BATCH) for _ in range(updates)]
    x_val, u_val, v_val, w_val = splits["val"]
    y_val = np.stack([u_val * u_val, v_val * v_val, w_val * w_val], axis=1)
    checkpoints = []
    gate_001 = None
    t0 = time.perf_counter()
    for step in range(updates):
        idx = batch_idx[step]
        _, g = loss_grad_clamp(x_tr[idx], y_tr[idx], w, HORIZON,
                               TARGET_TIMES, iv, clamp_steps)
        w, opt = adam_update(w, opt, g, lr=LR, clip=CLIP)
        if (step + 1) % 500 == 0 or step == 0:
            vn = eval_nmse(x_val, w, HORIZON, y_val, var, clamp_steps)
            vmax = max(vn)
            checkpoints.append({"step": step + 1, "val_max_nmse": vmax})
            if gate_001 is None and vmax <= 0.01:
                gate_001 = step + 1
    wall = time.perf_counter() - t0
    x_te, u_te, v_te, w_te = splits["test"]
    y_te = np.stack([u_te * u_te, v_te * v_te, w_te * w_te], axis=1)
    tn = eval_nmse(x_te, w, HORIZON, y_te, var, clamp_steps)
    vn_final = eval_nmse(x_val, w, HORIZON, y_val, var, clamp_steps)
    row = {
        "clamp_steps": clamp_steps, "seed": seed, "width": WIDTH,
        "horizon": HORIZON, "updates": updates, "lr": LR,
        "val_max_nmse_final": float(max(vn_final)),
        "test_max_nmse": float(max(tn)),
        "test_nmse_per_time": json.dumps([float(v) for v in tn]),
        "first_val_gate_001": gate_001,
        "pass_val_001": bool(max(vn_final) <= 0.01),
        "pass_test_001": bool(max(tn) <= 0.01),
        "wall_seconds": wall,
        "grad_check_D0_max_diff": grad_diff,
    }
    return row, w, checkpoints


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clamps", default="0,1,2,4,6")
    ap.add_argument("--seeds", default="9701,9702,9703,9704")
    ap.add_argument("--updates", type=int, default=UPDATES)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="pilot")
    args = ap.parse_args()
    clamps = [int(x) for x in args.clamps.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    jobs = [(d, s, args.updates) for d in clamps for s in seeds]
    rows, checkpoints, weights = [], [], {}
    with Pool(args.workers) as pool:
        for row, w, cps in pool.imap_unordered(run_one, jobs):
            rows.append(row)
            checkpoints.append({"clamp_steps": row["clamp_steps"],
                                "seed": row["seed"], "curve": cps})
            weights[f"c{row['clamp_steps']}_s{row['seed']}"] = w
            print(f"clamp={row['clamp_steps']} seed={row['seed']} "
                  f"val={row['val_max_nmse_final']:.4g} test={row['test_max_nmse']:.4g} "
                  f"gate={row['first_val_gate_001']} wall={row['wall_seconds']:.1f}s",
                  flush=True)
    rows.sort(key=lambda r: (r["clamp_steps"], r["seed"]))
    HERE.mkdir(parents=True, exist_ok=True)
    with open(HERE / f"io_time_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    np.savez_compressed(HERE / f"io_time_{args.tag}_weights.npz", **weights)
    summary = {}
    for d in clamps:
        rs = [r for r in rows if r["clamp_steps"] == d]
        summary[f"D{d}"] = {
            "n": len(rs),
            "pass_val_001": sum(r["pass_val_001"] for r in rs),
            "pass_test_001": sum(r["pass_test_001"] for r in rs),
            "median_val_max_nmse": float(np.median([r["val_max_nmse_final"] for r in rs])),
            "median_test_max_nmse": float(np.median([r["test_max_nmse"] for r in rs])),
            "gate_001_median": (None if all(r["first_val_gate_001"] is None for r in rs)
                                else float(np.median([r["first_val_gate_001"] for r in rs
                                                      if r["first_val_gate_001"] is not None]))),
            "median_wall_seconds": float(np.median([r["wall_seconds"] for r in rs])),
        }
    out = {
        "study": "io_time_evolution_pilot_v1",
        "description": "Input-side IO clamped/time-evolved for first D updates vs one-shot D=0; Original ARC W/phi/readout unchanged.",
        "task": "PS02 joint quadratic: u^2@t2, v^2@t4, w^2@t6; width28 horizon8, Gaussian init, Adam lr3e-3 clip1, batch32",
        "updates": args.updates, "clamps": clamps, "seeds": seeds,
        "summary": summary,
        "limits": f"Pilot only: width28, one synthetic task family, {len(seeds)} seeds, CPU NumPy, clamped-input IO is a derived delivery variant not present in frozen arc/core.py; no Transformer comparison.",
    }
    (HERE / f"io_time_{args.tag}_summary.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (HERE / f"io_time_{args.tag}_curves.json").write_text(
        json.dumps(checkpoints, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
