"""PS07 exploratory frozen-W IO selection pilot (no retraining of W).

Uses the 3 trained PS02 independent-group joint models (width 28, u^2/v^2/w^2),
validation 512 for selection and test 2048 for evaluation (no test selection).
Compares:
- fixed IO: pair (12,13), times t=2,4,6 (the training times)
- adaptive time only: pair (12,13), choose t in 1..8 per output on validation
- adaptive pair+time: choose any coordinate pair (p,q) and t in 1..8 per output
Selection cost in candidate evaluations is counted; test data never used for selection.
"""
from __future__ import annotations
import json
import math
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from arc.core import activation  # noqa: E402
from ps02_pilot import draw  # noqa: E402

N = 28
T = 8
SQRT2 = math.sqrt(2.0)


def states_roll(w, x, steps=T):
    h = x.copy()
    hs = []
    for _ in range(steps):
        h, _ = activation(h @ w.T)
        hs.append(h.copy())
    return np.array(hs)  # (T,B,N) index t-1 = output time t


def read(states, pair=(12, 13)):
    p, q = pair
    return (states[:, :, p] - states[:, :, q]) / SQRT2  # (T,B)


def main():
    z = np.load(HERE / "ps02_pilot_weights.npz")
    seeds = [8701, 8702, 8703]
    times_fixed = [1, 3, 5]  # zero-based columns for t=2,4,6
    results = []
    for seed in seeds:
        w = z[f"joint_{seed}"]
        sp = draw(seed, 28)
        x_tr, u_tr, v_tr, w_tr = sp["train"]
        var = [float(np.var(u_tr ** 2)), float(np.var(v_tr ** 2)), float(np.var(w_tr ** 2))]
        x_val, u_val, v_val, w_val = sp["val"]
        x_te, u_te, v_te, w_te = sp["test"]
        y_val = [u_val ** 2, v_val ** 2, w_val ** 2]
        y_te = [u_te ** 2, v_te ** 2, w_te ** 2]
        st_val = states_roll(w, x_val)
        st_te = states_roll(w, x_te)
        # fixed IO
        fixed_te = [float(np.mean((read(st_te)[t] - y_te[k]) ** 2) / var[k]) for k, t in enumerate(times_fixed)]
        # adaptive time only (pair 12,13)
        rt_val = read(st_val)
        rt_te = read(st_te)
        sel_t = []
        time_test = []
        for k in range(3):
            errs = [float(np.mean((rt_val[t] - y_val[k]) ** 2) / var[k]) for t in range(T)]
            best_t = int(np.argmin(errs))
            sel_t.append(best_t + 1)
            time_test.append(float(np.mean((rt_te[best_t] - y_te[k]) ** 2) / var[k]))
        # adaptive pair + time: all pairs p<q, all times
        pairs = [(p, q) for p in range(N) for q in range(p + 1, N)]
        sel_cfg = []
        pair_test = []
        # precompute pair outputs for val/test at all times
        for k in range(3):
            best = (float("inf"), None)
            for (p, q) in pairs:
                pv = (st_val[:, :, p] - st_val[:, :, q]) / SQRT2
                errs = [float(np.mean((pv[t] - y_val[k]) ** 2) / var[k]) for t in range(T)]
                tbest = int(np.argmin(errs))
                if errs[tbest] < best[0]:
                    best = (errs[tbest], (p, q, tbest + 1))
            _, (p, q, tsel) = best
            sel_cfg.append([p, q, tsel])
            pte = (st_te[tsel - 1, :, p] - st_te[tsel - 1, :, q]) / SQRT2
            pair_test.append(float(np.mean((pte - y_te[k]) ** 2) / var[k]))
        results.append({
            "seed": seed,
            "fixed_test_nmse": fixed_te,
            "adaptive_time_selected": sel_t,
            "adaptive_time_test_nmse": time_test,
            "adaptive_pair_time_selected": sel_cfg,
            "adaptive_pair_time_test_nmse": pair_test,
            "selection_candidates_time": 3 * T,
            "selection_candidates_pair_time": 3 * T * len(pairs),
            "selection_val_examples": int(len(x_val)),
        })
        print(seed, "fixed", np.round(fixed_te, 4), "time", sel_t, np.round(time_test, 4),
              "pair_time", sel_cfg, np.round(pair_test, 4))
    def agg(key):
        arr = np.array([r[key] for r in results])
        return {"per_seed": results[0][key] if False else [r[key] for r in results],
                "median_max": float(np.median(np.max(arr, axis=1))),
                "max_max": float(np.max(arr))}
    out = {"study": "ps07_io_selection_pilot", "seeds": seeds, "width": N,
           "fixed_test": {"median_max": float(np.median([max(r["fixed_test_nmse"]) for r in results])),
                          "per_seed": [r["fixed_test_nmse"] for r in results]},
           "adaptive_time_test": {"median_max": float(np.median([max(r["adaptive_time_test_nmse"]) for r in results])),
                                  "per_seed": [r["adaptive_time_test_nmse"] for r in results],
                                  "selected_times": [r["adaptive_time_selected"] for r in results]},
           "adaptive_pair_time_test": {"median_max": float(np.median([max(r["adaptive_pair_time_test_nmse"]) for r in results])),
                                       "per_seed": [r["adaptive_pair_time_test_nmse"] for r in results],
                                       "selected_pairs_times": [r["adaptive_pair_time_selected"] for r in results]},
           "selection_cost": {"time_candidates": 24, "pair_time_candidates": 3 * T * (N * (N - 1) // 2),
                              "val_examples": 512, "note": "one validation rollout yields all candidate times; pair search reuses states"},
           "limits": "PS02 independent-group 3 models only; fixed W frozen; selection on val512, test2048; pair selection changes readout coordinates (derived diagnostic, not Original ARC fixed-IO); no total-cost wall measurement."}
    (HERE / "PS07_IO_SELECTION_PILOT.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
