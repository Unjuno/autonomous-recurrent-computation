"""PS05 extension confirmation: zero-learning generalization on common/heterogeneous 20seed models.

Uses ps02_confirm20_groups_weights.npz (seeds 8901-8920, width 28) for the common
targets ((u+v)^2/2, uv, u^2+v^2) and heterogeneous targets (u^2, uv, u^4) at
t=2,4,6, plus the independent 20seed models (seeds 8801-8820) for comparison.
No training. Cases: fresh same range, scaled 0.8, extrapolate 1.2, sign negated,
corner grid, concurrent unused coords 5,6. Pass = all 3 outputs NMSE<=0.01
normalized by training-target variance.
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
from ps02_groups import draw, val_for, GROUPS, TIMES  # noqa: E402
from ps05_generalization_pilot import make_case  # noqa: E402

CASES = ["fresh_same_range", "scaled_0.8", "extrapolate_1.2", "sign_negated", "corner_grid", "concurrent_unused_56"]


def inputs_for(case, seed):
    if case == "concurrent_unused_56":
        r = np.random.default_rng(seed + 10000)
        n = 2048
        vals = r.uniform(-0.5, 0.5, (n, 3))
        x = np.zeros((n, 28)); x[:, :3] = vals
        x[:, 5] = r.uniform(-0.3, 0.3, n); x[:, 6] = r.uniform(-0.3, 0.3, n)
        return vals, x
    vals = make_case(case, seed)
    x = np.zeros((len(vals), 28)); x[:, :3] = vals
    return vals, x


def main():
    groups = {
        "common": ("ps02_confirm20_groups_weights.npz", "common_joint_{seed}", list(range(8901, 8921))),
        "heterogeneous": ("ps02_confirm20_groups_weights.npz", "heterogeneous_joint_{seed}", list(range(8901, 8921))),
        "independent": ("ps02_confirm20_weights.npz", "joint_{seed}", list(range(8801, 8821))),
    }
    out = {"study": "ps05_groups_confirm", "width": 28, "cases": {}, "zero_learning": True,
           "limits": "20 seeds per group; zero-learning evaluation on input transformations/functions from training family; width28 only."}
    for g, (fn, keyfmt, seeds) in groups.items():
        z = np.load(HERE / fn)
        kinds = GROUPS[g]
        for case in CASES:
            per = []
            for seed in seeds:
                sp = draw(seed, 28)
                _, ut, vt, wt = sp["train"]
                var = np.array([float(np.var(val_for(kinds[k], ut, vt, wt))) for k in range(3)])
                vals, x = inputs_for(case, seed)
                y = np.stack([val_for(kinds[k], vals[:, 0], vals[:, 1], vals[:, 2]) for k in range(3)], axis=1)
                # corner grid has len 27; val_for works on arrays; ensure values shape valid
                w = z[keyfmt.format(seed=seed)]
                o = rollout(x, w, 8)
                errs = [float(np.mean((o[:, c] - y[:, k]) ** 2) / var[k]) for k, c in enumerate(TIMES)]
                per.append({"seed": seed, "errs": errs, "max": max(errs), "pass": max(errs) <= .01})
            mx = [p["max"] for p in per]
            out["cases"][f"{g}|{case}"] = {"group": g, "case": case, "n": len(per),
                                           "pass_count": sum(p["pass"] for p in per),
                                           "median_max": float(np.median(mx)), "max_max": float(np.max(mx)),
                                           "per_seed": per}
            print(g, case, f"{out['cases'][f'{g}|{case}']['pass_count']}/20",
                  round(float(np.median(mx)), 5), round(float(np.max(mx)), 5), flush=True)
    (HERE / "PS05_GROUPS_CONFIRM.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
