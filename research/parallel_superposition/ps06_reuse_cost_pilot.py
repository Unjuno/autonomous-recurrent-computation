"""Cumulative-reuse pilot: does pretraining task A reduce acquisition cost of task B?

Width 28 Original ARC, inputs u,v ~ U[-0.5,0.5] at coords 0,1; A=u^2@t2, B=v^2@t4.
Conditions (seed 8701-8703, Adam lr0.003 clip1 batch32):
- scratch_B: train B only for B_UPDATES updates.
- pretrainA_then_B: train A for A_UPDATES, then B only for B_UPDATES.
Evaluate test NMSE for B (both conditions) and A retention (second condition only).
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
sys.path.insert(0, str(HERE))
from arc.core import adam_update, loss_grad, rollout, AdamState  # noqa: E402
from ps06_cumulative_pilot import draw, phase_train, WIDTH, HORIZON

A_UPDATES = 3000
B_UPDATES = 1500


def run(job):
    mode, seed = job
    sp = draw(seed)
    x_tr, u_tr, v_tr = sp["train"]
    var = np.array([float(np.var(u_tr ** 2)), float(np.var(v_tr ** 2))])
    rng_w = np.random.default_rng(seed + 1000)
    w = rng_w.normal(0, 1 / np.sqrt(WIDTH), (WIDTH, WIDTH))
    opt = AdamState.zeros(w)
    rng_b = np.random.default_rng(seed + 2000)
    if mode == "pretrainA_then_B":
        w, opt = phase_train(w, opt, rng_b, sp, "A", A_UPDATES, var)
    w, opt = phase_train(w, opt, rng_b, sp, "B", B_UPDATES, var)
    x_te, u_te, v_te = sp["test"]
    out = rollout(x_te, w, HORIZON)
    a_err = float(np.mean((out[:, 1] - u_te ** 2) ** 2)) / var[0]
    b_err = float(np.mean((out[:, 3] - v_te ** 2) ** 2)) / var[1]
    return {"mode": mode, "seed": seed, "A_updates": A_UPDATES if mode != "scratch_B" else 0,
            "B_updates": B_UPDATES, "A_nmse": a_err, "B_nmse": b_err,
            "pass_B": bool(b_err <= .01), "pass_A": bool(a_err <= .01),
            "pass_both": bool(a_err <= .01 and b_err <= .01)}


def main():
    modes = ["scratch_B", "pretrainA_then_B"]
    seeds = [8701, 8702, 8703]
    jobs = [(m, s) for m in modes for s in seeds]
    rows = []
    with Pool(6) as pool:
        for r in pool.imap_unordered(run, jobs):
            rows.append(r)
            print(r["mode"], r["seed"], round(r["B_nmse"], 5), round(r["A_nmse"], 5), flush=True)
    rows.sort(key=lambda r: (r["mode"], r["seed"]))
    with open(HERE / "ps06_reuse_cost_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    summary = {}
    for m in modes:
        rs = [r for r in rows if r["mode"] == m]
        summary[m] = {"n": len(rs), "pass_B": sum(r["pass_B"] for r in rs),
                      "pass_A": sum(r["pass_A"] for r in rs), "pass_both": sum(r["pass_both"] for r in rs),
                      "median_B_nmse": float(np.median([r["B_nmse"] for r in rs])),
                      "median_A_nmse": float(np.median([r["A_nmse"] for r in rs]))}
    out = {"study": "ps06_reuse_cost", "width": WIDTH, "A_updates": A_UPDATES, "B_updates": B_UPDATES,
           "seeds": seeds, "summary": summary,
           "limits": "3-seed exploratory two-task pilot; same task pair as PS06; pre-training A is not retained unless both pass."}
    (HERE / "ps06_reuse_cost_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
