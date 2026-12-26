"""PS02 minimal exploratory learning pilot (independent quadratic group).

Original ARC (single dense W, fixed activation/readout), inputs u,v,w ~ U[-0.5,0.5]
at coords 0,1,2 (rest zero), horizon 8, width 28. Fixed teacher assignment chosen
before runs (after ps02_feasibility.py confirmed analytical realizability):
  t=2: u^2, t=4: v^2, t=6: w^2.
Modes: single_u2 / single_v2 / single_w2 train one teacher per trajectory;
joint trains all three in one trajectory with one W. 3 exploratory seeds 8701-8703,
train2048 / val512 / test2048, batch32, FP64 Adam lr 3e-3 clip1, 6000 updates.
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
ALL_TARGETS = [(1, "u2"), (3, "v2"), (5, "w2")]  # zero-based columns t=2,4,6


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


def y_for(mode, u, v, w):
    if mode == "joint":
        return np.stack([u * u, v * v, w * w], axis=1), [c for c, _ in ALL_TARGETS]
    kind = mode.split("_")[1]
    if kind == "u2":
        return (u * u)[:, None], [1]
    if kind == "v2":
        return (v * v)[:, None], [3]
    if kind == "w2":
        return (w * w)[:, None], [5]
    raise ValueError(mode)


def init_w(seed, width=WIDTH):
    rng = np.random.default_rng(seed + 1000)
    return rng.normal(size=(width, width)) / np.sqrt(width)


def run_one(job):
    mode, seed, width = job
    splits = draw(seed, width)
    x_tr, u_tr, v_tr, w_tr = splits["train"]
    y_tr, times = y_for(mode, u_tr, v_tr, w_tr)
    times = np.array(times)
    var = np.array([float(np.var(y_tr[:, k])) for k in range(len(times))])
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
    # evaluate on all three canonical targets regardless of mode
    y_all = np.stack([u_te * u_te, v_te * v_te, w_te * w_te], axis=1)
    y_tr_all = np.stack([u_tr * u_tr, v_tr * v_tr, w_tr * w_tr], axis=1)
    var_all = np.array([float(np.var(y_tr_all[:, k])) for k in range(3)])
    nms = {}
    for k, (c, _) in enumerate(ALL_TARGETS):
        nms[str(c + 1)] = float(np.mean((out[:, c] - y_all[:, k]) ** 2)) / var_all[k]
    active_nms = [nms[str(c + 1)] for c in times]
    return {
        "study": "ps02_pilot", "width": width, "seed": seed, "mode": mode,
        "updates": UPDATES, "lr": LR, "schedule": "constant",
        "active_outputs": [int(c + 1) for c in times],
        "nmse_per_time": json.dumps(nms, sort_keys=True),
        "max_active_nmse": float(max(active_nms)),
        "pass_active_001": bool(max(active_nms) <= 0.01),
        "all_three_max_nmse": float(max(nms.values())),
        "wall_seconds": wall,
        "w_sha256": hashlib.sha256(w.tobytes()).hexdigest(),
    }, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="8701,8702,8703")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--modes", default="single_u2,single_v2,single_w2,joint")
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--width", type=int, default=WIDTH)
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    modes = args.modes.split(",")
    jobs = [(m, s, args.width) for m in modes for s in seeds]
    rows, weights = [], {}
    with Pool(args.workers) as pool:
        for row, w in pool.imap_unordered(run_one, jobs):
            rows.append(row); weights[f"{row['mode']}_{row['seed']}"] = w
            print(f"{row['mode']} s{row['seed']}: max_active={row['max_active_nmse']:.4g} all3={row['all_three_max_nmse']:.4g} pass={row['pass_active_001']}", flush=True)
    rows.sort(key=lambda r: (r["mode"], r["seed"]))
    with open(HERE / f"ps02_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    np.savez_compressed(HERE / f"ps02_{args.tag}_weights.npz", **weights)
    summary = {}
    for m in modes:
        rs = [r for r in rows if r["mode"] == m]
        summary[m] = {"n": len(rs), "pass_active": sum(r["pass_active_001"] for r in rs),
                      "median_max_active_nmse": float(np.median([r["max_active_nmse"] for r in rs])),
                      "median_all_three_max_nmse": float(np.median([r["all_three_max_nmse"] for r in rs]))}
    out = {"tag": args.tag, "width": args.width, "horizon": HORIZON, "updates": UPDATES, "lr": LR, "schedule": "constant",
           "targets_zero_based": ALL_TARGETS, "seeds": seeds, "modes": modes, "summary": summary,
           "params_per_model": args.width * args.width,
           "single_models_total_params": 3 * args.width * args.width}
    (HERE / f"ps02_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
