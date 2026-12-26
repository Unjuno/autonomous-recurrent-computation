"""PS07 extension confirmation: frozen-W IO selection on common/heterogeneous 20seed models.

Uses ps02_confirm20_groups_weights.npz (seeds 8901-8920, width 28) with the same
frozen-W selection protocol as ps07_io_selection_confirm.py: validation512 selects
time-only (pair 12,13) or any pair x time per output; test2048 is never used for
selection. Reports selected configurations and test NMSE.
"""
from __future__ import annotations
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from ps02_pilot import draw  # noqa: E402
from ps07_io_selection_confirm import (N, T, SQRT2, PAIRS, TIMES_FIXED,  # noqa: E402
                                       states_roll, read)

SEEDS = list(range(8901, 8921))


def run_group(group):
    z = np.load(HERE / "ps02_confirm20_groups_weights.npz")
    results = []
    for seed in SEEDS:
        w = z[f"{group}_joint_{seed}"]
        sp = draw(seed, 28)
        x_tr, u_tr, v_tr, w_tr = sp["train"]
        kinds = {"common": [0.5 * (u_tr + v_tr) ** 2, u_tr * v_tr, u_tr ** 2 + v_tr ** 2],
                 "heterogeneous": [u_tr ** 2, u_tr * v_tr, u_tr ** 4]}[group]
        var = [float(np.var(k)) for k in kinds]
        x_val, u_val, v_val, w_val = sp["val"]
        x_te, u_te, v_te, w_te = sp["test"]
        y_val = {"common": [0.5 * (u_val + v_val) ** 2, u_val * v_val, u_val ** 2 + v_val ** 2],
                 "heterogeneous": [u_val ** 2, u_val * v_val, u_val ** 4]}[group]
        y_te = {"common": [0.5 * (u_te + v_te) ** 2, u_te * v_te, u_te ** 2 + v_te ** 2],
                "heterogeneous": [u_te ** 2, u_te * v_te, u_te ** 4]}[group]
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
        print(group, seed, "fixed", np.round(fixed_te, 4), "time", sel_t,
              "pair_time", sel_cfg, flush=True)
    summary = {
        "n": len(SEEDS),
        "fixed_test": {"median_max": float(np.median([max(r["fixed_test_nmse"]) for r in results])),
                       "max_max": float(np.max([max(r["fixed_test_nmse"]) for r in results])),
                       "pass_all_3": int(sum(max(r["fixed_test_nmse"]) <= .01 for r in results))},
        "adaptive_time_test": {"median_max": float(np.median([max(r["adaptive_time_test_nmse"]) for r in results])),
                               "selected_times_counter": {str(k): v for k, v in Counter(tuple(r["adaptive_time_selected"]) for r in results).items()}},
        "adaptive_pair_time_test": {"median_max": float(np.median([max(r["adaptive_pair_time_test_nmse"]) for r in results])),
                                    "selected_configs_counter": {str(k): v for k, v in Counter(tuple(tuple(x) for x in r["adaptive_pair_time_selected"]) for r in results).items()}},
    }
    return {"summary": summary, "per_seed": results}


def main():
    out = {"study": "ps07_io_selection_groups_confirm", "width": N, "seeds": SEEDS,
           "groups": {}, "limits": "PS02 common/heterogeneous 20 models; frozen W; val512 selection, test2048 evaluation; derived diagnostic."}
    for g in ("common", "heterogeneous"):
        out["groups"][g] = run_group(g)
        print(g, json.dumps(out["groups"][g]["summary"], indent=1))
    (HERE / "PS07_IO_SELECTION_GROUPS_CONFIRM.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
