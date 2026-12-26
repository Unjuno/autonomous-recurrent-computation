"""PS06 related-task confirmation: does pretraining A=u^2@t2 reduce total cost to acquire B=u^4@t4?

Width28 Original ARC, u,v ~ U[-0.5,0.5] at coords 0,1 (v unused), horizon4.
A=u^2 at t=2; B=u^4 at t=4 (u^4 is the squared value of A's computation, an
intentionally related/shared-mechanism pair vs the independent u^2/v^2 pair).
Modes: joint (A+B from scratch), preA1k_replay (A 1000 then A+B joint),
preA3k_replay (A 3000 then A+B joint). Gate: val512 both NMSE<=0.01, checked
every 250 updates, max 6000; seeds 9101-9120 pre-registered, same protocol as
ps06_cost_to_gate_confirm.py.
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
from ps02_pilot import draw  # noqa: E402

WIDTH, HORIZON, LR, CLIP, BATCH = 28, 4, 0.003, 1.0, 32
MAX_UPDATES = 6000
GATE_EVERY = 250
GATE = 0.01
SEEDS = list(range(9101, 9121))


def targets(kind, u, v):
    if kind == "A":
        return np.stack([u * u], axis=1), np.array([1])
    if kind == "B":
        return np.stack([u ** 4], axis=1), np.array([3])
    if kind == "AB":
        return np.stack([u * u, u ** 4], axis=1), np.array([1, 3])
    raise ValueError(kind)


def eval_parts(w, x, u, v, var):
    out = rollout(x, w, HORIZON)
    a = float(np.mean((out[:, 1] - u * u) ** 2) / var[0])
    b = float(np.mean((out[:, 3] - u ** 4) ** 2) / var[1])
    return a, b


def train_one(job):
    mode, seed = job
    sp = draw(seed, 28)
    x_tr, u_tr, v_tr, _ = sp["train"]
    x_val, u_val, v_val, _ = sp["val"]
    x_te, u_te, v_te, _ = sp["test"]
    y_ab_tr, _ = targets("AB", u_tr, v_tr)
    var = np.array([float(np.var(y_ab_tr[:, 0])), float(np.var(y_ab_tr[:, 1]))])
    rng_w = np.random.default_rng(seed + 1000)
    w = rng_w.normal(0, 1 / np.sqrt(WIDTH), (WIDTH, WIDTH))
    opt = AdamState.zeros(w)
    rng_b = np.random.default_rng(seed + 2000)

    def do_steps(kind, n):
        nonlocal w, opt
        y, times = targets(kind, u_tr, v_tr)
        iv = 1.0 / var if kind == "AB" else 1.0 / var[0:1] if kind == "A" else 1.0 / var[1:2]
        for _ in range(n):
            idx = rng_b.integers(0, 2048, BATCH)
            _, g = loss_grad(x_tr[idx], y[idx], w, HORIZON, times, iv)
            w, opt = adam_update(w, opt, g, lr=LR, clip=CLIP)

    total = 0
    if mode == "preA1k_replay":
        do_steps("A", 1000); total = 1000
    elif mode == "preA3k_replay":
        do_steps("A", 3000); total = 3000
    gate_update = None
    while total < MAX_UPDATES:
        n = min(GATE_EVERY, MAX_UPDATES - total)
        do_steps("AB", n); total += n
        av, bv = eval_parts(w, x_val, u_val, v_val, var)
        if av <= GATE and bv <= GATE:
            gate_update = total
            break
    at, bt = eval_parts(w, x_te, u_te, v_te, var)
    return {"mode": mode, "seed": seed, "updates_used": total, "gate_update": gate_update,
            "test_A_at_stop": at, "test_B_at_stop": bt,
            "pass_both_test_at_stop": bool(at <= GATE and bt <= GATE),
            "pretrain_updates": 1000 if mode == "preA1k_replay" else (3000 if mode == "preA3k_replay" else 0)}


def main():
    modes = ["joint", "preA1k_replay", "preA3k_replay"]
    jobs = [(m, s) for m in modes for s in SEEDS]
    rows = []
    with Pool(12) as pool:
        for r in pool.imap_unordered(train_one, jobs):
            rows.append(r)
            print(r["mode"], r["seed"], "gate", r["gate_update"], "test", r["pass_both_test_at_stop"], flush=True)
    rows.sort(key=lambda r: (r["mode"], r["seed"]))
    with open(HERE / "ps06_related_cost_confirm_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    summary = {}
    for m in modes:
        rs = [r for r in rows if r["mode"] == m]
        gates = [r["gate_update"] for r in rs if r["gate_update"] is not None]
        summary[m] = {"n": len(rs), "n_gated": len(gates),
                      "median_gate_update": float(np.median(gates)) if gates else None,
                      "gate_updates": [r["gate_update"] for r in rs],
                      "n_pass_both_test_at_stop": sum(r["pass_both_test_at_stop"] for r in rs),
                      "median_test_A_at_stop": float(np.median([r["test_A_at_stop"] for r in rs])),
                      "median_test_B_at_stop": float(np.median([r["test_B_at_stop"] for r in rs])),
                      "updates_used_median": float(np.median([r["updates_used"] for r in rs]))}
    out = {"study": "ps06_related_cost_confirm", "width": WIDTH, "horizon": HORIZON,
           "gate": GATE, "gate_every": GATE_EVERY, "max_updates": MAX_UPDATES,
           "seeds": SEEDS, "task_A": "u^2 at t=2", "task_B": "u^4 at t=4 (related squared intermediate)",
           "summary": summary,
           "preregistered_expectation": "If related-task A pretraining is cumulatively reused, preA modes reach the both-task gate in <=70% (30% reduction) of joint total updates; otherwise joint is cheaper.",
           "limits": "20 pre-registered seeds per mode, single width/related pair, Adam only, 250-update discrete gate; total updates include pretraining."}
    (HERE / "ps06_related_cost_confirm_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
