"""PS02 exploratory group comparison (common-intermediate and heterogeneous).

Fixed protocol: Original ARC width 28, inputs u,v,w ~ U[-0.5,0.5] at coords0,1,2,
horizon8, train2048/val512/test2048, batch32, FP64 Adam lr 3e-3 clip1, 6000 updates,
constant lr, exploratory seeds 8701-8703. Fixed teacher assignment at t=2,4,6:
- independent: u^2, v^2, w^2
- common: (u+v)^2/2, u*v, u^2+v^2   (shared quadratic intermediates of u,v)
- heterogeneous: u^2, u*v, u^4       (mixed degree 2/2/4)
Modes: single_0, single_1, single_2 (one teacher per trajectory) and joint (all 3).
"""
from __future__ import annotations
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import csv
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from arc.core import adam_update, loss_grad, rollout, AdamState  # noqa: E402

WIDTH = 28
HORIZON = 8
LR = 0.003
CLIP = 1.0
BATCH = 32
UPDATES = 6000
TRAIN, VAL, TEST = 2048, 512, 2048
TIMES = [1, 3, 5]  # zero-based columns for 1-based t=2,4,6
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


def run_one(job):
    group, mode, seed = job
    kinds = GROUPS[group]
    width = WIDTH
    splits = draw(seed, width)
    x_tr, u_tr, v_tr, w_tr = splits["train"]
    y_all_tr = np.stack([val_for(k, u_tr, v_tr, w_tr) for k in kinds], axis=1)
    if mode == "joint":
        active_idx = [0, 1, 2]
    else:
        active_idx = [int(mode.split("_")[1])]
    times = np.array([TIMES[i] for i in active_idx], dtype=int)
    y_tr = y_all_tr[:, active_idx]
    var = np.array([float(np.var(y_tr[:, k])) for k in range(len(active_idx))])
    iv = 1.0 / var
    w = init_w(seed, width)
    opt = AdamState.zeros(w)
    rng_b = np.random.default_rng(seed + 2000)
    batch_idx = [rng_b.integers(0, TRAIN, BATCH) for _ in range(UPDATES)]
    t0 = time.perf_counter()
    for step in range(UPDATES):
        idx = batch_idx[step]
        _, g = loss_grad(x_tr[idx], y_tr[idx], w, HORIZON, times, iv)
        w, opt = adam_update(w, opt, g, lr=LR, clip=CLIP)
    wall = time.perf_counter() - t0
    x_te, u_te, v_te, w_te = splits["test"]
    out = rollout(x_te, w, HORIZON)
    y_all_te = np.stack([val_for(k, u_te, v_te, w_te) for k in kinds], axis=1)
    var_all = np.array([float(np.var(y_all_tr[:, k])) for k in range(3)])
    nms = []
    for k in range(3):
        nms.append(float(np.mean((out[:, TIMES[k]] - y_all_te[:, k]) ** 2)) / var_all[k])
    active_nms = [nms[i] for i in active_idx]
    return {
        "study": "ps02_groups", "group": group, "width": width, "seed": seed, "mode": mode,
        "kinds": json.dumps(kinds), "updates": UPDATES, "lr": LR,
        "active_targets": json.dumps([kinds[i] for i in active_idx]),
        "nmse_t2": nms[0], "nmse_t4": nms[1], "nmse_t6": nms[2],
        "max_active_nmse": float(max(active_nms)),
        "max_all3_nmse": float(max(nms)),
        "pass_active_001": bool(max(active_nms) <= 0.01),
        "wall_seconds": wall,
        "w_sha256": hashlib.sha256(w.tobytes()).hexdigest(),
    }, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="common,heterogeneous")
    ap.add_argument("--seeds", default="8701,8702,8703")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--modes", default="single_0,single_1,single_2,joint")
    ap.add_argument("--tag", default="pilot_groups")
    args = ap.parse_args()
    groups = args.groups.split(",")
    seeds = [int(x) for x in args.seeds.split(",")]
    modes = args.modes.split(",")
    jobs = [(grp, m, s) for grp in groups for m in modes for s in seeds]
    rows, weights = [], {}
    with Pool(args.workers) as pool:
        for row, w in pool.imap_unordered(run_one, jobs):
            rows.append(row); weights[f"{row['group']}_{row['mode']}_{row['seed']}"] = w
            print(f"{row['group']} {row['mode']} s{row['seed']}: active={row['max_active_nmse']:.4g} all3={row['max_all3_nmse']:.4g} pass={row['pass_active_001']}", flush=True)
    rows.sort(key=lambda r: (r["group"], r["mode"], r["seed"]))
    tag = args.tag
    with open(HERE / f"ps02_{tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    np.savez_compressed(HERE / f"ps02_{tag}_weights.npz", **weights)
    summary = {}
    for grp in groups:
        for m in modes:
            rs = [r for r in rows if r["group"] == grp and r["mode"] == m]
            summary[f"{grp}|{m}"] = {
                "n": len(rs), "pass_active": sum(r["pass_active_001"] for r in rs),
                "median_max_active_nmse": float(np.median([r["max_active_nmse"] for r in rs])),
                "median_max_all3_nmse": float(np.median([r["max_all3_nmse"] for r in rs])),
            }
    out = {"tag": tag, "width": WIDTH, "horizon": HORIZON, "updates": UPDATES, "lr": LR,
           "schedule": "constant", "groups": GROUPS, "seeds": seeds, "summary": summary}
    (HERE / f"ps02_{tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
