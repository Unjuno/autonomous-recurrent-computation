"""PS06 optimizer-variant comparison on the PS02 independent joint task (20 seeds).

Derived training comparison (not Original ARC mechanism): width28 Original ARC,
inputs u,v,w ~ U[-0.5,0.5], tasks u^2@t2, v^2@t4, w^2@t6, 6000 updates,
batch32, seeds 9201-9220. Compares Adam, SGD, RMSprop, AdamW under the same
budget and reports pass_active (all 3 outputs NMSE<=0.01) and wall time.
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
from arc.core import rollout, AdamState, adam_update, loss_grad  # noqa: E402
from ps02_pilot import draw, TRAIN, BATCH, UPDATES, LR, CLIP, WIDTH, HORIZON, ALL_TARGETS  # noqa: E402

SEEDS = list(range(9201, 9221))
OPTS = ["adam", "sgd", "rmsprop", "adamw"]


def init_w(seed, width=WIDTH):
    rng = np.random.default_rng(seed + 1000)
    return rng.normal(size=(width, width)) / np.sqrt(width)


def run(job):
    opt_name, seed = job
    sp = draw(seed, WIDTH)
    x_tr, u_tr, v_tr, w_tr = sp["train"]
    x_te, u_te, v_te, w_te = sp["test"]
    y_tr, times = None, np.array([c for c, _ in ALL_TARGETS])
    y_all_tr = np.stack([u_tr * u_tr, v_tr * v_tr, w_tr * w_tr], axis=1)
    var_all = np.array([float(np.var(y_all_tr[:, k])) for k in range(3)])
    # joint targets at times [1,3,5]
    y_tr_joint = y_all_tr
    iv = 1.0 / var_all
    w = init_w(seed, WIDTH)
    rng_b = np.random.default_rng(seed + 2000)
    batch_idx = [rng_b.integers(0, TRAIN, BATCH) for _ in range(UPDATES)]
    if opt_name == "adam":
        opt = AdamState.zeros(w)
    elif opt_name == "adamw":
        opt = AdamState.zeros(w)
    elif opt_name == "rmsprop":
        sq = np.zeros_like(w)
    else:
        pass
    lr = 0.003 if opt_name in ("adam", "adamw", "rmsprop") else 0.03
    wd = 0.01 if opt_name == "adamw" else 0.0
    t0 = __import__("time").perf_counter()
    for step in range(UPDATES):
        idx = batch_idx[step]
        _, g = loss_grad(x_tr[idx], y_tr_joint[idx], w, HORIZON, times, iv)
        if opt_name == "adam":
            w, opt = adam_update(w, opt, g, lr=lr, clip=CLIP)
        elif opt_name == "adamw":
            # decoupled weight decay
            w = w * (1 - lr * wd)
            w, opt = adam_update(w, opt, g, lr=lr, clip=CLIP)
        elif opt_name == "rmsprop":
            sq = 0.9 * sq + 0.1 * (g * g)
            w = w - lr * g / (np.sqrt(sq) + 1e-8)
            w = np.clip(w, -10, 10)
        else:  # sgd
            w = w - lr * g
            w = np.clip(w, -10, 10)
    wall = __import__("time").perf_counter() - t0
    out = rollout(x_te, w, HORIZON)
    nms = [float(np.mean((out[:, c] - (u_te * u_te if k == 0 else v_te * v_te if k == 1 else w_te * w_te)) ** 2)) / var_all[k]
           for k, c in enumerate([1, 3, 5])]
    return {"optimizer": opt_name, "seed": seed, "max_active_nmse": float(max(nms)),
            "pass_active_001": bool(max(nms) <= 0.01), "wall_seconds": wall,
            "nmse_per_output": [float(x) for x in nms]}


def main():
    jobs = [(o, s) for o in OPTS for s in SEEDS]
    rows = []
    with Pool(8) as pool:
        for r in pool.imap_unordered(run, jobs):
            rows.append(r)
            print(r["optimizer"], r["seed"], round(r["max_active_nmse"], 5), r["pass_active_001"], flush=True)
    rows.sort(key=lambda r: (r["optimizer"], r["seed"]))
    with open(HERE / "ps06_optimizer_variants_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    summary = {}
    for o in OPTS:
        rs = [r for r in rows if r["optimizer"] == o]
        summary[o] = {"n": len(rs), "pass_active": sum(r["pass_active_001"] for r in rs),
                      "median_max_active_nmse": float(np.median([r["max_active_nmse"] for r in rs])),
                      "median_wall_seconds": float(np.median([r["wall_seconds"] for r in rs]))}
    out = {"study": "ps06_optimizer_variants", "width": WIDTH, "updates": UPDATES, "seeds": SEEDS,
           "optimizers": OPTS, "summary": summary,
           "limits": "20 seeds per optimizer, single task family, width28, constant-ish lr (SGD/RMSprop fixed; Adam/AdamW 0.003), no GN variants."}
    (HERE / "ps06_optimizer_variants_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
PY