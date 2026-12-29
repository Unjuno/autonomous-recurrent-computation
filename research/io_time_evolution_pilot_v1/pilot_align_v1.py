"""Pilot: align external input with the output/readout representation vs raw coord0.

Original ARC core unchanged (single dense W, fixed activation, fixed readout
coords 12/13). Scalar analytic task: u ~ U[-0.5,0.5], targets u^2 at t=2 and
u^4 at t=4 (read at columns 1 and 3), width 28, horizon 6, 6000 updates,
8 seeds, train2048/val512/test2048, batch32 Adam lr3e-3 clip1.
Arms differ ONLY in initial-state placement of the scalar input:
  coord0:       h0[0] = u (standard raw input coordinate)
  readout_pair: h0 = r * u = (u/sqrt2 at 12, -u/sqrt2 at 13)
                (input placed in the same differential readout representation
                 as the output path; r^T h0 = u)
Derived input-alignment pilot only; NOT Original ARC evidence beyond this test.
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
from arc.core import adam_update, loss_grad, rollout, AdamState  # noqa: E402

WIDTH = 28
HORIZON = 6
LR = 0.003
CLIP = 1.0
BATCH = 32
TRAIN, VAL, TEST = 2048, 512, 2048
TIMES = np.array([1, 3])  # t=2, t=4
ARMS = ("coord0", "readout_pair")


def make_initial(u, arm, width=WIDTH):
    m = len(u)
    h0 = np.zeros((m, width))
    if arm == "coord0":
        h0[:, 0] = u
    elif arm == "readout_pair":
        h0[:, 12] = u / np.sqrt(2.0)
        h0[:, 13] = -u / np.sqrt(2.0)
    else:
        raise ValueError(arm)
    return h0


def draw(seed):
    rng = np.random.default_rng(seed)
    n = TRAIN + VAL + TEST
    u = rng.uniform(-0.5, 0.5, n)
    out = {}
    i = 0
    for name, m in (("train", TRAIN), ("val", VAL), ("test", TEST)):
        uu = u[i:i + m]
        y = np.stack([uu * uu, uu ** 4], axis=1)
        out[name] = (uu, y)
        i += m
    return out


def init_w(seed, width=WIDTH):
    rng = np.random.default_rng(seed + 1000)
    return rng.normal(size=(width, width)) / np.sqrt(width)


def eval_nmse(u, w, y, var, arm):
    h0 = make_initial(u, arm)
    out = rollout(h0, w, HORIZON)
    return [float(np.mean((out[:, c] - y[:, k]) ** 2)) / var[k]
            for k, c in enumerate(TIMES)]


def run_one(job):
    arm, seed, updates, ckpt_every = job
    sp = draw(seed)
    u_tr, y_tr = sp["train"]
    u_val, y_val = sp["val"]
    u_te, y_te = sp["test"]
    var = np.array([float(np.var(y_tr[:, k])) for k in (0, 1)])
    iv = 1.0 / var
    x_tr = make_initial(u_tr, arm)
    w = init_w(seed, WIDTH)
    opt = AdamState.zeros(w)
    rng_b = np.random.default_rng(seed + 2000)
    batch_idx = [rng_b.integers(0, TRAIN, BATCH) for _ in range(updates)]
    curve = []
    gate_001, gate_01 = None, None
    t0 = time.perf_counter()
    for step in range(updates):
        idx = batch_idx[step]
        _, g = loss_grad(x_tr[idx], y_tr[idx], w, HORIZON, TIMES, iv)
        w, opt = adam_update(w, opt, g, lr=LR, clip=CLIP)
        if (step + 1) % ckpt_every == 0 or step == 0:
            vn = eval_nmse(u_val, w, y_val, var, arm)
            vmax = max(vn)
            curve.append([step + 1, vmax])
            if gate_001 is None and vmax <= 0.01:
                gate_001 = step + 1
            if gate_01 is None and vmax <= 0.1:
                gate_01 = step + 1
    wall = time.perf_counter() - t0
    tn = eval_nmse(u_te, w, y_te, var, arm)
    vn_final = eval_nmse(u_val, w, y_val, var, arm)
    row = {
        "arm": arm, "seed": seed, "width": WIDTH, "horizon": HORIZON,
        "updates": updates, "lr": LR, "checkpoint_every": ckpt_every,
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
    ap.add_argument("--arms", default="coord0,readout_pair")
    ap.add_argument("--seeds", default="9901,9902,9903,9904,9905,9906,9907,9908")
    ap.add_argument("--updates", type=int, default=6000)
    ap.add_argument("--checkpoint-every", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="align_v1")
    args = ap.parse_args()
    arms = args.arms.split(",")
    seeds = [int(x) for x in args.seeds.split(",")]
    jobs = [(a, s, args.updates, args.checkpoint_every) for a in arms for s in seeds]
    rows, curves = [], []
    with Pool(args.workers) as pool:
        for row, curve in pool.imap_unordered(run_one, jobs):
            rows.append(row)
            curves.append({"arm": row["arm"], "seed": row["seed"], "curve": curve})
            print(f"{row['arm']} s{row['seed']}: val={row['val_max_nmse_final']:.4g} "
                  f"test={row['test_max_nmse']:.4g} gate01={row['first_val_gate_01']} "
                  f"gate001={row['first_val_gate_001']} wall={row['wall_seconds']:.1f}s",
                  flush=True)
    rows.sort(key=lambda r: (r["arm"], r["seed"]))
    with open(HERE / f"io_time_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    base = {int(r["seed"]): float(r["test_max_nmse"])
            for r in rows if r["arm"] == "coord0"}
    for a in arms:
        rs = [r for r in rows if r["arm"] == a]
        g001 = [r["first_val_gate_001"] for r in rs if r["first_val_gate_001"] is not None]
        g01 = [r["first_val_gate_01"] for r in rs if r["first_val_gate_01"] is not None]
        summary[a] = {
            "n": len(rs),
            "pass_val_001": sum(r["pass_val_001"] for r in rs),
            "pass_test_001": sum(r["pass_test_001"] for r in rs),
            "median_val_max_nmse": float(np.median([float(r["val_max_nmse_final"]) for r in rs])),
            "median_test_max_nmse": float(np.median([float(r["test_max_nmse"]) for r in rs])),
            "gate_001_median": float(np.median(g001)) if g001 else None,
            "gate_001_reached": len(g001),
            "gate_01_median": float(np.median(g01)) if g01 else None,
            "gate_01_reached": len(g01),
            "paired_test_wins_vs_coord0": sum(1 for r in rs if int(r["seed"]) in base
                                               and float(r["test_max_nmse"]) < base[int(r["seed"])]),
            "median_wall_seconds": float(np.median([float(r["wall_seconds"]) for r in rs])),
        }
    out = {
        "study": "io_time_input_alignment_pilot_v1",
        "description": "Input placed in raw coord0 vs differential readout/representation r*u; fixed ARC W/phi/readout; task u^2@t2,u^4@t4 width28 horizon6.",
        "updates": args.updates, "arms": arms, "seeds": seeds,
        "summary": summary,
        "limits": "Derived input-alignment pilot only; scalar analytic task, width28, CPU NumPy, 8 seeds; not a general ARC/Transformer claim.",
    }
    (HERE / f"io_time_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (HERE / f"io_time_{args.tag}_curves.json").write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
