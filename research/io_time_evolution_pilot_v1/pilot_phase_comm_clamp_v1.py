"""Pilot: clamp-D2 input-side time evolution on the phase-comm multi-memory task.

Fixed Original ARC core W/phi/readout (width56, horizon27, input coords0..7
A1..A4,B1..B4, fixed readout 12/13). Same task/targets as
research/phase_synchronization/phase_comm_learning.py:
 products at t=8..11 (cols7..10), recall A at cols15..18, recall B cols19..22,
 products again cols23..26. Adam lr3e-3 cosine -> 3e-4 over 12000 updates,
 batch32, FP64, clip1, Gaussian init seed+1000.
Arms D=0 (standard one-shot) vs D=2 (clamp input coords0..7 for first 2 updates).
Derived input-IO pilot only; NOT Original ARC evidence beyond this protocol.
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
from arc.core import activation, adam_update, loss_grad, AdamState  # noqa: E402

WIDTH = 56
HORIZON = 27
LR_HI, LR_LO = 0.003, 0.0003
CLIP = 1.0
BATCH = 32
TRAIN, VAL, TEST = 2048, 512, 2048
T_PROD1 = list(range(7, 11))
T_RECA = list(range(15, 19))
T_RECB = list(range(19, 23))
T_PROD2 = list(range(23, 27))
ACTIVE = T_PROD1 + T_RECA + T_RECB + T_PROD2
PROD_IDX = T_PROD1 + T_PROD2
REC_IDX = T_RECA + T_RECB


def draw(seed, width=WIDTH):
    rng = np.random.default_rng(seed)
    n = TRAIN + VAL + TEST
    vals = rng.uniform(-0.4, 0.4, (n, 8))
    out = {}
    i = 0
    for name, m in (("train", TRAIN), ("val", VAL), ("test", TEST)):
        v = vals[i:i + m]
        x = np.zeros((m, width))
        x[:, :8] = v
        out[name] = (x, v[:, :4], v[:, 4:])
        i += m
    return out


def targets(A, B):
    y = [A[:, k] * B[:, k] for k in range(4)]
    y += [A[:, k] for k in range(4)]
    y += [B[:, k] for k in range(4)]
    y += [A[:, k] * B[:, k] for k in range(4)]
    return np.stack(y, axis=1)


def init_w(seed, width=WIDTH):
    rng = np.random.default_rng(seed + 1000)
    return rng.normal(size=(width, width)) / math.sqrt(width)


def rollout_clamp(x, w, steps, clamp_steps):
    h = x.copy()
    hs = [h]
    ds = []
    ps = []
    for j in range(steps):
        z = h @ w.T
        hraw, d = activation(z)
        if j < clamp_steps:
            hraw[:, :8] = x[:, :8]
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
            adj[:, :8] = 0.0
        dz = adj * ds[j]
        g += dz.T @ hs[j]
        adj = dz @ w
    return loss, g


def eval_metrics(x, A, B, w, var, clamp_steps):
    out, _, _ = rollout_clamp(x, w, HORIZON, clamp_steps)
    y = targets(A, B)
    nms = [float(np.mean((out[:, c] - y[:, k]) ** 2)) / var[k]
           for k, c in enumerate(ACTIVE)]
    max_prod = max(nms[i] for i, c in enumerate(ACTIVE) if c in PROD_IDX)
    max_rec = max(nms[i] for i, c in enumerate(ACTIVE) if c in REC_IDX)
    return max_prod, max_rec


def run_one(job):
    clamp_steps, seed, updates = job
    sp = draw(seed)
    x_tr, A_tr, B_tr = sp["train"]
    y_tr = targets(A_tr, B_tr)
    var = np.array([float(np.var(y_tr[:, k])) for k in range(16)])
    var = np.where(var > 0, var, 1.0)
    iv = 1.0 / var
    w = init_w(seed)
    grad_diff = None
    if clamp_steps == 0 and seed == 7001:
        idx0 = np.arange(32)
        _, g0 = loss_grad_clamp(x_tr[idx0], y_tr[idx0], w, HORIZON, ACTIVE, iv, 0)
        _, g_ref = loss_grad(x_tr[idx0], y_tr[idx0], w, HORIZON, np.array(ACTIVE), iv)
        grad_diff = float(np.max(np.abs(g0 - g_ref)))
    opt = AdamState.zeros(w)
    rng_b = np.random.default_rng(seed + 2000)
    batch_idx = [rng_b.integers(0, TRAIN, BATCH) for _ in range(updates)]
    x_val, A_val, B_val = sp["val"]
    x_te, A_te, B_te = sp["test"]
    t0 = time.perf_counter()
    for step in range(updates):
        idx = batch_idx[step]
        _, g = loss_grad_clamp(x_tr[idx], y_tr[idx], w, HORIZON, ACTIVE, iv, clamp_steps)
        frac = step / max(1, updates - 1)
        lr = LR_LO + (LR_HI - LR_LO) * 0.5 * (1.0 + math.cos(math.pi * frac))
        w, opt = adam_update(w, opt, g, lr=lr, clip=CLIP)
    wall = time.perf_counter() - t0
    vp, vr = eval_metrics(x_val, A_val, B_val, w, var, clamp_steps)
    tp, tr = eval_metrics(x_te, A_te, B_te, w, var, clamp_steps)
    row = {
        "clamp_steps": clamp_steps, "seed": seed, "width": WIDTH, "horizon": HORIZON,
        "updates": updates, "val_max_product_nmse": vp, "val_max_recall_nmse": vr,
        "test_max_product_nmse": tp, "test_max_recall_nmse": tr,
        "pass_val_both_001": bool(vp <= 0.01 and vr <= 0.01),
        "pass_test_both_001": bool(tp <= 0.01 and tr <= 0.01),
        "wall_seconds": wall, "grad_check_D0_max_diff": grad_diff,
    }
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clamps", default="0,2")
    ap.add_argument("--seeds", default="7001,7002,7003,7004")
    ap.add_argument("--updates", type=int, default=12000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="phase_comm_clamp_v1")
    args = ap.parse_args()
    clamps = [int(x) for x in args.clamps.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    jobs = [(d, s, args.updates) for d in clamps for s in seeds]
    rows = []
    with Pool(args.workers) as pool:
        for row in pool.imap_unordered(run_one, jobs):
            rows.append(row)
            print(f"D{row['clamp_steps']} s{row['seed']}: "
                  f"val_prod={row['val_max_product_nmse']:.4g} val_rec={row['val_max_recall_nmse']:.4g} "
                  f"test_prod={row['test_max_product_nmse']:.4g} test_rec={row['test_max_recall_nmse']:.4g} "
                  f"wall={row['wall_seconds']:.1f}s", flush=True)
    rows.sort(key=lambda r: (r["clamp_steps"], r["seed"]))
    with open(HERE / f"io_time_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for d in clamps:
        rs = [r for r in rows if r["clamp_steps"] == d]
        summary[f"D{d}"] = {
            "n": len(rs),
            "pass_val_both_001": sum(r["pass_val_both_001"] for r in rs),
            "pass_test_both_001": sum(r["pass_test_both_001"] for r in rs),
            "median_test_max_product_nmse": float(np.median([r["test_max_product_nmse"] for r in rs])),
            "median_test_max_recall_nmse": float(np.median([r["test_max_recall_nmse"] for r in rs])),
            "median_wall_seconds": float(np.median([r["wall_seconds"] for r in rs])),
        }
    out = {
        "study": "io_time_phase_comm_clamp_v1",
        "description": "Phase-comm multi-memory task width56 horizon27, cosine lr3e-3->3e-4, 12000 updates; D0 one-shot vs D2 clamp input coords0..7; fixed ARC core.",
        "updates": args.updates, "clamps": clamps, "seeds": seeds,
        "summary": summary,
        "limits": "Derived input-IO pilot; CPU NumPy width56; clamped input not in frozen arc/core.py; no Transformer claim.",
    }
    (HERE / f"io_time_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
