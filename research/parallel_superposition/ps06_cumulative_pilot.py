"""PS06 minimal exploratory sequential acquisition pilot (width 28 Original ARC).

Tasks on same inputs u,v ~ U[-0.5,0.5] at coords 0,1:
  A: u^2 at t=2 (column 1)
  B: v^2 at t=4 (column 3)
Groups (3000 updates/phase, total 6000, FP64 Adam lr 0.003 clip1 batch32):
- no_replay: phase1 A only, phase2 B only
- replay: phase1 A only, phase2 A+B jointly (equal weights)
- joint: both A+B from scratch for 6000 updates
- reverse_no_replay: phase1 B only, phase2 A only (order control)
Evaluation on independent test 2048; per-target NMSE normalized by training target variance.
"""
from __future__ import annotations
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from arc.core import adam_update, loss_grad, rollout, AdamState  # noqa: E402

WIDTH = 28
HORIZON = 4
LR = 0.003
CLIP = 1.0
BATCH = 32
PHASE = 3000
TRAIN, TEST = 2048, 2048


def draw(seed):
    rng = np.random.default_rng(seed)
    n = TRAIN + TEST
    uv = rng.uniform(-0.5, 0.5, (n, 2))
    out = {}
    for name, start, m in (("train", 0, TRAIN), ("test", TRAIN, TEST)):
        v = uv[start:start + m]
        x = np.zeros((m, WIDTH)); x[:, 0] = v[:, 0]; x[:, 1] = v[:, 1]
        out[name] = (x, v[:, 0], v[:, 1])
    return out


def make_y(kind, u, v):
    if kind == "A":
        return (u * u)[:, None], np.array([1])
    if kind == "B":
        return (v * v)[:, None], np.array([3])
    if kind == "AB":
        return np.stack([u * u, v * v], axis=1), np.array([1, 3])
    raise ValueError(kind)


def phase_train(w, opt, rng_b, splits, kind, updates, var):
    x_tr, u_tr, v_tr = splits["train"]
    y, times = make_y(kind, u_tr, v_tr)
    if kind == "A":
        iv = 1.0 / var[0:1]
    elif kind == "B":
        iv = 1.0 / var[1:2]
    else:
        iv = 1.0 / var
    for _ in range(updates):
        idx = rng_b.integers(0, TRAIN, BATCH)
        _, g = loss_grad(x_tr[idx], y[idx], w, HORIZON, times, iv)
        w, opt = adam_update(w, opt, g, lr=LR, clip=CLIP)
    return w, opt


def run_one(job):
    group, seed = job
    splits = draw(seed)
    x_tr, u_tr, v_tr = splits["train"]
    y_tr_ab, _ = make_y("AB", u_tr, v_tr)
    # normalization variances from training targets
    var = np.array([float(np.var(y_tr_ab[:, 0])), float(np.var(y_tr_ab[:, 1]))])
    rng_w = np.random.default_rng(seed + 1000)
    w = rng_w.normal(0, 1 / np.sqrt(WIDTH), (WIDTH, WIDTH))
    opt = AdamState.zeros(w)
    rng_b = np.random.default_rng(seed + 2000)
    if group == "no_replay":
        w, opt = phase_train(w, opt, rng_b, splits, "A", PHASE, var)
        mid = None
        w, opt = phase_train(w, opt, rng_b, splits, "B", PHASE, var)
    elif group == "reverse_no_replay":
        w, opt = phase_train(w, opt, rng_b, splits, "B", PHASE, var)
        mid = None
        w, opt = phase_train(w, opt, rng_b, splits, "A", PHASE, var)
    elif group == "replay":
        w, opt = phase_train(w, opt, rng_b, splits, "A", PHASE, var)
        w, opt = phase_train(w, opt, rng_b, splits, "AB", PHASE, var)
    elif group == "joint":
        w, opt = phase_train(w, opt, rng_b, splits, "AB", 2 * PHASE, var)
    else:
        raise ValueError(group)
    x_te, u_te, v_te = splits["test"]
    out = rollout(x_te, w, HORIZON)
    a_err = float(np.mean((out[:, 1] - u_te ** 2) ** 2)) / var[0]
    b_err = float(np.mean((out[:, 3] - v_te ** 2) ** 2)) / var[1]
    return {
        "group": group, "seed": seed, "width": WIDTH, "phase1_updates": PHASE, "updates_total": 2 * PHASE,
        "A_nmse": a_err, "B_nmse": b_err,
        "pass_A": bool(a_err <= .01), "pass_B": bool(b_err <= .01),
        "pass_both": bool(a_err <= .01 and b_err <= .01),
    }, w


def main():
    modes = ["no_replay", "reverse_no_replay", "replay", "joint"]
    seeds = [8701, 8702, 8703]
    jobs = [(m, s) for m in modes for s in seeds]
    rows, weights = [], {}
    with Pool(4) as pool:
        for row, w in pool.imap_unordered(run_one, jobs):
            rows.append(row); weights[f"{row['group']}_{row['seed']}"] = w
            print(row["group"], row["seed"], round(row["A_nmse"], 5), round(row["B_nmse"], 5), row["pass_both"], flush=True)
    rows.sort(key=lambda r: (r["group"], r["seed"]))
    with open(HERE / "ps06_cumulative_pilot_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    np.savez_compressed(HERE / "ps06_cumulative_pilot_weights.npz", **weights)
    summary = {}
    for m in modes:
        rs = [r for r in rows if r["group"] == m]
        summary[m] = {"n": len(rs),
                      "pass_both": sum(r["pass_both"] for r in rs),
                      "pass_A": sum(r["pass_A"] for r in rs), "pass_B": sum(r["pass_B"] for r in rs),
                      "median_A_nmse": float(np.median([r["A_nmse"] for r in rs])),
                      "median_B_nmse": float(np.median([r["B_nmse"] for r in rs]))}
    out = {"study": "ps06_cumulative_pilot", "width": WIDTH, "horizon": HORIZON, "lr": LR,
           "phase_updates": PHASE, "total_updates": 2 * PHASE, "seeds": seeds, "summary": summary,
           "task_A": "u^2 at t=2", "task_B": "v^2 at t=4", "input_range": [-0.5, 0.5],
           "limits": "Exploratory 3-seed sequential retention pilot only; single width/task pair; no GN/gradient variants or 20-seed confirmation."}
    (HERE / "ps06_cumulative_pilot_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
