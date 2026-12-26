"""T1 cause analysis after the exploration gate failed (joint pass 1/5 w14, 2/5 w28).

Re-trains the joint group deterministically (same init/batch/data as t1_acquisition)
and records train/test per-time NMSE at updates 3000, 6000, 9000, 12000 to test
whether the repeated square at t=18 is optimization-budget limited.
"""
from __future__ import annotations
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from t1_acquisition import (draw_data, group_spec, make_targets, init_weight,  # noqa: E402
                            STEPS, LR, CLIP, BATCH, TRAIN, UPDATES)
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from arc.core import adam_update, loss_grad, rollout, AdamState  # noqa: E402

CHECKPOINTS = (3000, 6000, 9000, 12000)


def evaluate(w, spec, variant, var, splits, split, times):
    x, a, b = splits[split]
    out = rollout(x, w, STEPS)
    y = make_targets(spec, variant, a, b)
    return {str(t + 1): float(np.mean((out[:, t] - y[:, k]) ** 2)) / var[k]
            for k, (t, _) in enumerate(spec)}


def run(job):
    variant, width, seed = job
    group = "joint"
    splits = draw_data(seed, width)
    spec = group_spec(variant, group)
    times = np.array([t for t, _ in spec], dtype=int)
    x_tr, a_tr, b_tr = splits["train"]
    y_tr = make_targets(spec, variant, a_tr, b_tr)
    var = np.array([float(np.var(y_tr[:, k])) for k in range(len(times))])
    iv = 1.0 / var
    w = init_weight(width, seed)
    opt = AdamState.zeros(w)
    rng_b = np.random.default_rng(seed + 2000)
    t0 = time.perf_counter()
    recs = []
    for step in range(1, max(CHECKPOINTS) + 1):
        idx = rng_b.integers(0, TRAIN, BATCH)
        _, g = loss_grad(x_tr[idx], y_tr[idx], w, STEPS, times, iv)
        w, opt = adam_update(w, opt, g, lr=LR, clip=CLIP)
        if step in CHECKPOINTS:
            tr = evaluate(w, spec, variant, var, splits, "train", times)
            te = evaluate(w, spec, variant, var, splits, "test", times)
            recs.append({"variant": variant, "width": width, "seed": seed, "updates": step,
                         "train_max": max(tr.values()), "test_max": max(te.values()),
                         "train_t18": tr.get("18", float("nan")), "test_t18": te.get("18", float("nan")),
                         "test_per_time": json.dumps(te, sort_keys=True)})
            print(f"{variant} w{width} s{seed} u{step}: train_max={max(tr.values()):.4g} "
                  f"test_max={max(te.values()):.4g} test_t18={te.get('18'):.4g}", flush=True)
    return {"width": width, "seed": seed, "wall": time.perf_counter() - t0, "recs": recs}


def main():
    jobs = [("square", 14, s) for s in range(8101, 8106)] + [("square", 28, s) for s in range(8101, 8106)]
    rows = []
    with Pool(4) as pool:
        for res in pool.imap_unordered(run, jobs):
            rows.extend(res["recs"])
    with open(HERE / "t1_diagnose_joint_update_curve.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
