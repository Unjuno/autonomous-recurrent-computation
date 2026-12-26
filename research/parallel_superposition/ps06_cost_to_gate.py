"""PS06 cumulative reuse: updates-to-validation-gate comparison.

Width 28 Original ARC, inputs u,v ~ U[-0.5,0.5] at coords 0,1, horizon4,
tasks A=u^2@t2, B=v^2@t4. Train 1536 (from ps02 train 2048 minus val? use
ps02 draw: train2048 for training; val512 for gate; test2048 final).
Modes:
- joint: A+B joint loss from scratch, gate every 250 updates up to 6000.
- preA1k_replay: train A only 1000 updates, then A+B joint until gate (total updates incl pretrain).
- preA3k_replay: train A only 3000 updates, then A+B joint until gate.
Record first validation update where both A and B NMSE <=0.01 (gate), final test
at gate, total updates; 3 seeds 8701-8703.
"""
from __future__ import annotations
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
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


def targets(kind, u, v):
    if kind == "A":
        return np.stack([u * u], axis=1), np.array([1])
    if kind == "B":
        return np.stack([v * v], axis=1), np.array([3])
    if kind == "AB":
        return np.stack([u * u, v * v], axis=1), np.array([1, 3])
    raise ValueError(kind)


def eval_parts(w, x, u, v, var):
    out = rollout(x, w, HORIZON)
    a = float(np.mean((out[:, 1] - u * u) ** 2) / var[0])
    b = float(np.mean((out[:, 3] - v * v) ** 2) / var[1])
    return a, b


def train_one(job):
    mode, seed = job
    sp = draw(seed, 28)
    x_tr, u_tr, v_tr, w_tr = sp["train"]
    x_val, u_val, v_val, w_val = sp["val"]
    x_te, u_te, v_te, w_te = sp["test"]
    y_ab_tr, _ = targets("AB", u_tr, v_tr)
    var = np.array([float(np.var(y_ab_tr[:, 0])), float(np.var(y_ab_tr[:, 1]))])
    rng_w = np.random.default_rng(seed + 1000)
    w = rng_w.normal(0, 1 / np.sqrt(WIDTH), (WIDTH, WIDTH))
    opt = AdamState.zeros(w)
    rng_b = np.random.default_rng(seed + 2000)

    def do_steps(kind, n):
        nonlocal w, opt
        y, times = targets(kind, u_tr, v_tr)
        if kind == "A":
            iv = 1.0 / var[0:1]
        elif kind == "B":
            iv = 1.0 / var[1:2]
        else:
            iv = 1.0 / var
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
    gate_test = None
    while total < MAX_UPDATES:
        n = min(GATE_EVERY, MAX_UPDATES - total)
        do_steps("AB", n); total += n
        av, bv = eval_parts(w, x_val, u_val, v_val, var)
        if av <= GATE and bv <= GATE:
            gate_update = total
            at, bt = eval_parts(w, x_te, u_te, v_te, var)
            gate_test = {"A": at, "B": bt}
            break
    if gate_test is None:
        at, bt = eval_parts(w, x_te, u_te, v_te, var)
        gate_test = {"A": at, "B": bt}
    return {"mode": mode, "seed": seed, "updates_used": total, "gate_update": gate_update,
            "test_A_at_stop": gate_test["A"], "test_B_at_stop": gate_test["B"],
            "pass_both_test_at_stop": bool(gate_test["A"] <= GATE and gate_test["B"] <= GATE),
            "pretrain_updates": 1000 if mode == "preA1k_replay" else (3000 if mode == "preA3k_replay" else 0)}


def main():
    modes = ["joint", "preA1k_replay", "preA3k_replay"]
    seeds = [8701, 8702, 8703]
    jobs = [(m, s) for m in modes for s in seeds]
    rows = []
    with Pool(6) as pool:
        for r in pool.imap_unordered(train_one, jobs):
            rows.append(r)
            print(r["mode"], r["seed"], "gate", r["gate_update"], "updates", r["updates_used"],
                  "test_pass", r["pass_both_test_at_stop"], flush=True)
    rows.sort(key=lambda r: (r["mode"], r["seed"]))
    summary = {}
    for m in modes:
        rs = [r for r in rows if r["mode"] == m]
        gates = [r["gate_update"] for r in rs if r["gate_update"] is not None]
        summary[m] = {"n": len(rs), "n_gated": len(gates),
                      "median_gate_update": float(np.median(gates)) if gates else None,
                      "gate_updates": [r["gate_update"] for r in rs],
                      "n_pass_both_test_at_stop": sum(r["pass_both_test_at_stop"] for r in rs),
                      "updates_used": [r["updates_used"] for r in rs]}
    out = {"study": "ps06_cost_to_gate", "width": WIDTH, "horizon": HORIZON,
           "gate": GATE, "gate_every": GATE_EVERY, "max_updates": MAX_UPDATES,
           "seeds": seeds, "summary": summary,
           "limits": "3-seed pilot; gate measured on validation512 every250 updates; total updates include pretraining; width28 only."}
    (HERE / "ps06_cost_to_gate_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
