"""PS07 confirmation: frozen-W IO selection over 20 pre-registered seeds.

Uses ps02_confirm20_weights.npz (independent joint seeds 8801-8820, width 28),
validation 512 for selection and test 2048 for evaluation. Reuses the PS07 pilot
protocol: fixed pair (12,13) at times t=2,4,6; adaptive time only; adaptive pair
(p,q) + time over all 378 pairs x 8 times per output. Reports selected configs
and test NMSE (normalized by training-target variance). No retraining.
"""
from __future__ import annotations
import json
import math
import sys
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from arc.core import activation  # noqa: E402
from ps02_pilot import draw  # noqa: E402

N, T = 28, 8
SQRT2 = math.sqrt(2.0)
SEEDS = list(range(8801, 8821))
PAIRS = [(p, q) for p in range(N) for q in range(p + 1, N)]
TIMES_FIXED = [1, 3, 5]


def states_roll(w, x, steps=T):
    h = x.copy()
    hs = []
    for _ in range(steps):
        h, _ = activation(h @ w.T)
        hs.append(h.copy())
    return np.array(hs)  # (T,B,N)


def read(states, pair=(12, 13)):
    p, q = pair
    return (states[:, :, p] - states[:, :, q]) / SQRT2


def main():
    z = np.load(HERE / "ps02_confirm20_weights.npz")
    results = []
    for seed in SEEDS:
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
        rt_val, rt_te = read(st_val), read(st_te)
        fixed_te = [float(np.mean((rt_te[t] - y_te[k]) ** 2) / var[k]) for k, t in enumerate(TIMES_FIXED)]
        sel_t, time_test = [], []
        for k in range(3):
            errs = [float(np.mean((rt_val[t] - y_val[k]) ** 2) / var[k]) for t in range(T)]
            bt = int(np.argmin(errs))
            sel_t.append(bt + 1)
            time_test.append(float(np.mean((rt_te[bt] - y_te[k]) ** 2) / var[k]))
        sel_cfg, pair_test = [], []
        for k in range(3):
            best = (float("inf"), None)
            for (p, q) in PAIRS:
                pv = (st_val[:, :, p] - st_val[:, :, q]) / SQRT2
                errs = np.mean((pv - y_val[k][None, :]) ** 2, axis=1) / var[k]
                tb = int(np.argmin(errs))
                if float(errs[tb]) < best[0]:
                    best = (float(errs[tb]), (p, q, tb + 1))
            _, (p, q, ts) = best
            sel_cfg.append([p, q, ts])
            pte = (st_te[ts - 1, :, p] - st_te[ts - 1, :, q]) / SQRT2
            pair_test.append(float(np.mean((pte - y_te[k]) ** 2) / var[k]))
        results.append({"seed": seed, "fixed_test_nmse": fixed_te,
                        "adaptive_time_selected": sel_t, "adaptive_time_test_nmse": time_test,
                        "adaptive_pair_time_selected": sel_cfg, "adaptive_pair_time_test_nmse": pair_test})
        print(seed, "fixed", np.round(fixed_te, 4), "time", sel_t, np.round(time_test, 4),
              "pair_time", sel_cfg, np.round(pair_test, 4), flush=True)

    def stats(key, maxable=True):
        arr = np.array([r[key] for r in results])
        if maxable:
            return {"median_max": float(np.median(np.max(arr, axis=1))), "max_max": float(np.max(arr))}
        return {}

    summary = {
        "n": len(SEEDS),
        "fixed_test": {"median_max": float(np.median([max(r["fixed_test_nmse"]) for r in results])),
                       "max_max": float(np.max([max(r["fixed_test_nmse"]) for r in results])),
                       "pass_all_3": int(sum(max(r["fixed_test_nmse"]) <= .01 for r in results))},
        "adaptive_time_test": {"median_max": float(np.median([max(r["adaptive_time_test_nmse"]) for r in results])),
                               "max_max": float(np.max([max(r["adaptive_time_test_nmse"]) for r in results])),
                               "selected_times_counter": {str(k): v for k, v in Counter(tuple(r["adaptive_time_selected"]) for r in results).items()}},
        "adaptive_pair_time_test": {"median_max": float(np.median([max(r["adaptive_pair_time_test_nmse"]) for r in results])),
                                    "max_max": float(np.max([max(r["adaptive_pair_time_test_nmse"]) for r in results])),
                                    "selected_configs_counter": {str(k): v for k, v in Counter(tuple(tuple(x) for x in r["adaptive_pair_time_selected"]) for r in results).items()}},
        "selection_cost": {"time_candidates": 24, "pair_time_candidates": 3 * T * len(PAIRS),
                           "val_examples": 512,
                           "note": "one validation rollout yields all candidate times; pair search reuses states"},
    }
    out = {"study": "ps07_io_selection_confirm", "width": N, "seeds": SEEDS, "summary": summary,
           "per_seed": results,
           "limits": "PS02 independent-group 20 models; fixed W frozen; selection on val512, test2048; derived diagnostic, not Original ARC fixed-IO; no wall-time total cost."}
    (HERE / "PS07_IO_SELECTION_CONFIRM.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
