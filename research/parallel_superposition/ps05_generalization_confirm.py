"""PS05 confirmation: zero-learning generalization on 20 pre-registered seeds.

Uses the 20 independent-group joint width-28 PS02 confirmation models
(ps02_confirm20_weights.npz, seeds 8801-8820; u^2,v^2,w^2 at t=2,4,6) with the
same cases as ps05_generalization_pilot.py and ps05_extra_pilot.py. No new
training. Reports pass counts (all three outputs NMSE<=0.01 normalized by
training-target variance) and median/max max-output NMSE per case.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from arc.core import rollout  # noqa: E402
from ps05_generalization_pilot import make_case as make_gen_case  # noqa: E402
from ps05_extra_pilot import make_case as make_extra_case, base_var  # noqa: E402

SEEDS = list(range(8801, 8821))
GEN_CASES = ["fresh_same_range", "scaled_0.8", "extrapolate_1.2", "correlated_line", "corner_grid", "sign_negated"]
EXTRA_CASES = ["positive_quadrant", "mixed_sign_quadrants", "translated_shift_target_shifted",
               "translated_shift_target_original", "concurrent_unused_56", "concurrent_unused_3456"]


def main():
    weights = np.load(HERE / "ps02_confirm20_weights.npz")
    res = {}
    for case in GEN_CASES + EXTRA_CASES:
        per = []
        for seed in SEEDS:
            w = weights[f"joint_{seed}"]
            var = base_var(seed)
            if case in GEN_CASES:
                vals = make_gen_case(case, seed)
                x = np.zeros((len(vals), 28)); x[:, :3] = vals
                y = np.stack([vals[:, 0] ** 2, vals[:, 1] ** 2, vals[:, 2] ** 2], axis=1)
            else:
                x, y = make_extra_case(case, seed)
            out = rollout(x, w, 8)
            errs = [float(np.mean((out[:, c] - y[:, k]) ** 2) / var[k]) for k, c in enumerate([1, 3, 5])]
            per.append({"seed": seed, "errs": errs, "max": max(errs), "pass": max(errs) <= .01})
        maxes = [p["max"] for p in per]
        res[case] = {"n": len(SEEDS), "pass_count": int(sum(p["pass"] for p in per)),
                     "median_max": float(np.median(maxes)), "max_max": float(np.max(maxes)),
                     "per_seed": per}
        print(case, res[case]["pass_count"], "/", len(SEEDS), round(res[case]["median_max"], 5), round(res[case]["max_max"], 5), flush=True)
    out = {"study": "ps05_generalization_confirm", "width": 28, "seeds": SEEDS,
           "models": "ps02_confirm20_weights.npz independent joint seeds 8801-8820",
           "cases": res, "zero_learning": True,
           "limits": "20-seed zero-learning evaluation of independent-group width-28 joint models only; common/heterogeneous groups not covered."}
    (HERE / "PS05_GENERALIZATION_CONFIRM.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
