"""PS05 extension: additional zero-learning generalization/interference checks on PS02 joint models.

Cases:
- positive_quadrant: u,v,w ~ U[0,0.5] (unseen sign combination)
- mixed_sign_quadrants: u,w ~ U[-0.5,0], v ~ U[0,0.5]
- translated_shift_target_shifted: feed x'=x+0.1 (x~U[-0.4,0.4]), target (x')^2
- translated_shift_target_original: same feed, target x^2 (requires subtracting offset; not trained)
- concurrent_unused_56: base inputs + random values in unused coords 5,6; target base squares
- concurrent_unused_3456: base inputs + random values in unused coords 3..6; target base squares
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


def base_var(seed):
    r = np.random.default_rng(seed)
    xyz = r.uniform(-0.5, 0.5, (3072, 3))[:2048]
    y = np.stack([xyz[:, 0] ** 2, xyz[:, 1] ** 2, xyz[:, 2] ** 2], axis=1)
    return np.var(y, axis=0)


def make_case(name, seed):
    r = np.random.default_rng(seed + 10000)
    n = 2048
    x = np.zeros((n, 28))
    if name == "positive_quadrant":
        vals = r.uniform(0, 0.5, (n, 3)); x[:, :3] = vals; y = vals ** 2
    elif name == "mixed_sign_quadrants":
        vals = np.stack([r.uniform(-0.5, 0, n), r.uniform(0, 0.5, n), r.uniform(-0.5, 0, n)], axis=1)
        x[:, :3] = vals; y = vals ** 2
    elif name == "translated_shift_target_shifted":
        raw = r.uniform(-0.4, 0.4, (n, 3)); val = raw + 0.1
        x[:, :3] = val; y = val ** 2
    elif name == "translated_shift_target_original":
        raw = r.uniform(-0.4, 0.4, (n, 3)); val = raw + 0.1
        x[:, :3] = val; y = raw ** 2
    elif name == "concurrent_unused_56":
        vals = r.uniform(-0.5, 0.5, (n, 3)); x[:, :3] = vals
        x[:, 5] = r.uniform(-0.3, 0.3, n); x[:, 6] = r.uniform(-0.3, 0.3, n)
        y = vals ** 2
    elif name == "concurrent_unused_3456":
        vals = r.uniform(-0.5, 0.5, (n, 3)); x[:, :3] = vals
        x[:, 3:7] = r.uniform(-0.2, 0.2, (n, 4))
        y = vals ** 2
    else:
        raise ValueError(name)
    return x, y


def main():
    weights = np.load(HERE / "ps02_pilot_weights.npz")
    seeds = [8701, 8702, 8703]
    cases = ["positive_quadrant", "mixed_sign_quadrants", "translated_shift_target_shifted",
             "translated_shift_target_original", "concurrent_unused_56", "concurrent_unused_3456"]
    res = {}
    for case in cases:
        per, all_errs = [], []
        for seed in seeds:
            w = weights[f"joint_{seed}"]
            var = base_var(seed)
            x, y = make_case(case, seed)
            out = rollout(x, w, 8)
            errs = [float(np.mean((out[:, c] - y[:, k]) ** 2) / var[k]) for k, c in enumerate([1, 3, 5])]
            per.append({"seed": seed, "errs": errs, "max": max(errs), "pass": max(errs) <= .01})
            all_errs.append(max(errs))
        res[case] = {"per_seed": per, "median_max": float(np.median(all_errs)),
                     "max_max": float(np.max(all_errs)),
                     "pass_count": int(sum(p["pass"] for p in per)), "n": len(seeds)}
        print(case, res[case])
    out = {"study": "ps05_extra_pilot", "seeds": seeds, "cases": res,
           "limits": "3 independent-group joint width-28 models only; zero-learning diagnostic; fails in translated-to-original composition expected as task changes."}
    (HERE / "PS05_EXTRA_PILOT.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
