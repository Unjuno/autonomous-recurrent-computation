"""PS05 exploratory zero-learning generalization checks on PS02 joint width-28 models.

Loads the 3 trained joint models (independent group u^2,v^2,w^2 at t=2,4,6,
seeds 8701-8703) and evaluates on:
- fresh same-range test values U[-0.5,0.5] (new data seed)
- scaled input range U[-0.4,0.4]
- extrapolation U[-0.6,0.6] (outside training/central support)
- correlated line v=-u
- discrete corner grid {-0.5,0,0.5}^3
- sign-negated inputs (-u,-v,-w) (target squares unchanged)
No new training. Limited to independent group, width28, 3 seeds.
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


def make_case(name, rng=None):
    if name == "fresh_same_range":
        r = np.random.default_rng(9000 + rng)
        return r.uniform(-0.5, 0.5, (2048, 3))
    if name == "scaled_0.8":
        r = np.random.default_rng(9100 + rng)
        return r.uniform(-0.4, 0.4, (2048, 3))
    if name == "extrapolate_1.2":
        r = np.random.default_rng(9200 + rng)
        return r.uniform(-0.6, 0.6, (2048, 3))
    if name == "correlated_line":
        r = np.random.default_rng(9300 + rng)
        u = r.uniform(-0.5, 0.5, 2048)
        w = r.uniform(-0.5, 0.5, 2048)
        return np.stack([u, -u, w], axis=1)
    if name == "corner_grid":
        vals = np.array([-0.5, 0.0, 0.5])
        g = np.array([[a, b, c] for a in vals for b in vals for c in vals])
        return g
    if name == "sign_negated":
        r = np.random.default_rng(9400 + rng)
        return -r.uniform(-0.5, 0.5, (2048, 3))
    raise ValueError(name)


def main():
    weights = np.load(HERE / "ps02_pilot_weights.npz")
    seeds = [8701, 8702, 8703]
    cases = ["fresh_same_range", "scaled_0.8", "extrapolate_1.2", "correlated_line", "corner_grid", "sign_negated"]
    res = {}
    for case in cases:
        all_errs = []
        per_seed = []
        for seed in seeds:
            w = weights[f"joint_{seed}"]
            # original training variance for normalization (independent tasks u2,v2,w2)
            r = np.random.default_rng(seed)
            n = 2048 + 512 + 2048
            xyz_tr = r.uniform(-0.5, 0.5, (n, 3))[:2048]
            var = np.var(np.stack([xyz_tr[:, 0] ** 2, xyz_tr[:, 1] ** 2, xyz_tr[:, 2] ** 2], axis=1), axis=0)
            vals = make_case(case, seed)
            x = np.zeros((len(vals), 28)); x[:, :3] = vals
            y = np.stack([vals[:, 0] ** 2, vals[:, 1] ** 2, vals[:, 2] ** 2], axis=1)
            out = rollout(x, w, 8)
            errs = [float(np.mean((out[:, c] - y[:, k]) ** 2) / var[k]) for k, c in enumerate([1, 3, 5])]
            per_seed.append({"seed": seed, "errs": errs, "max": max(errs), "pass": max(errs) <= .01,
                             "max_abs_input": float(np.max(np.abs(vals)))})
            all_errs.append(errs)
        arr = np.array(all_errs)
        res[case] = {
            "per_seed": per_seed,
            "median_max_err": float(np.median([p["max"] for p in per_seed])),
            "max_max_err": float(np.max([p["max"] for p in per_seed])),
            "pass_count": int(sum(p["pass"] for p in per_seed)),
            "n": len(seeds),
            "median_per_output": [float(x) for x in np.median(arr, axis=0)],
        }
        print(case, res[case])
    out = {"study": "ps05_generalization_pilot", "width": 28, "seeds": seeds,
           "cases": res,
           "limits": "Zero-learning evaluation of 3 independent-group joint models only; no common/heterogeneous groups, no retraining, no concurrent-calculation test; exploratory."}
    (HERE / "PS05_GENERALIZATION_PILOT.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
