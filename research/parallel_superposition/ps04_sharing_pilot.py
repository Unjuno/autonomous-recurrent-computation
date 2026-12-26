"""PS04 exploratory sharing diagnostic on PS02 joint models (zero new learning).

Compare independent, common-intermediate, and heterogeneous joint models
(width 28, seeds 8701-8703) by single-coordinate outgoing-column ablation:
zero W[:,j] for internal coordinate j (3..27 excluding readout 12,13), measure
the increase in NMSE at each of the 3 output times (t=2,4,6), and compute
top-k overlap of most influential coordinates between outputs. Shared top
coordinates indicate overlapping influential internal state dimensions (proxy
only, not circuit identity)."""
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
from ps02_pilot import draw  # noqa: E402


def target(kind, u, v, w):
    return {
        "u2": u * u, "v2": v * v, "w2": w * w, "uv": u * v,
        "half_uv_square": .5 * (u + v) ** 2, "u2+v2": u * u + v * v, "u4": u ** 4,
    }[kind]


GROUPS = {
    "independent": ["u2", "v2", "w2"],
    "common": ["half_uv_square", "uv", "u2+v2"],
    "heterogeneous": ["u2", "uv", "u4"],
}
TIMES = [1, 3, 5]


def eval_err(w, x, kinds, u, v, wv, iv):
    out = rollout(x, w, 8)
    errs = []
    for k, c in enumerate(TIMES):
        tgt = target(kinds[k], u, v, wv)
        errs.append(float(np.mean((out[:, c] - tgt) ** 2)) * iv[k])
    return np.array(errs)


def main():
    files = {
        "independent": ("ps02_pilot_weights.npz", "joint_{seed}"),
        "common": ("ps02_pilot_groups_weights.npz", "common_joint_{seed}"),
        "heterogeneous": ("ps02_pilot_groups_weights.npz", "heterogeneous_joint_{seed}"),
    }
    seeds = [8701, 8702, 8703]
    internal = [j for j in range(28) if j not in (0, 1, 2, 12, 13)]
    ktop = 4
    results = {}
    for group, (fn, keyfmt) in files.items():
        z = np.load(HERE / fn)
        kinds = GROUPS[group]
        gres = []
        for seed in seeds:
            w = z[keyfmt.format(seed=seed)]
            x_tr, ut, vt, wt = draw(seed, 28)["train"]
            x, u, v, wv = draw(seed, 28)["test"]
            n = 256
            x, u, v, wv = x[:n], u[:n], v[:n], wv[:n]
            # training target variance as normalizer
            var = [float(np.var(target(kinds[k], ut, vt, wt))) for k in range(3)]
            iv = [1.0 / max(v0, 1e-12) for v0 in var]
            base = eval_err(w, x, kinds, u, v, wv, iv)
            sens = np.zeros((len(internal), 3))
            for i, j in enumerate(internal):
                wp = w.copy()
                wp[:, j] = 0.0
                sens[i] = eval_err(wp, x, kinds, u, v, wv, iv) - base
            top = []
            for k in range(3):
                idx = np.argsort(sens[:, k])[-ktop:][::-1]
                top.append(set(internal[i] for i in idx))
            overlaps = {}
            for a, b in ((0, 1), (0, 2), (1, 2)):
                inter = len(top[a] & top[b])
                union = len(top[a] | top[b])
                overlaps[f"{a}_{b}"] = {"intersection": inter, "jaccard": inter / union if union else 0.0}
            gres.append({"seed": seed, "baseline_err": [float(x) for x in base],
                         "top_{0}".format(ktop): [sorted(t) for t in top],
                         "overlaps": overlaps,
                         "shared_top_coords": sorted(set().union(*top) & set.intersection(*top)) if False else sorted((top[0] & top[1]) | (top[0] & top[2]) | (top[1] & top[2])),
                         })
        agg = {}
        for a, b in ((0, 1), (0, 2), (1, 2)):
            agg[f"{a}_{b}"] = {
                "mean_intersection": float(np.mean([r["overlaps"][f"{a}_{b}"]["intersection"] for r in gres])),
                "mean_jaccard": float(np.mean([r["overlaps"][f"{a}_{b}"]["jaccard"] for r in gres])),
            }
        results[group] = {"kinds": kinds, "per_seed": gres, "aggregate_overlap": agg,
                          "mean_baseline_err": [float(x) for x in np.mean([r["baseline_err"] for r in gres], axis=0)]}
        print(group, "baseline", results[group]["mean_baseline_err"], "agg", agg)
    out = {"study": "ps04_sharing_pilot", "width": 28, "seeds": seeds, "top_k": ktop,
           "internal_coords": internal, "groups": results,
           "limits": "Outgoing-column ablation sensitivity proxy only; single task family, 3 seeds, 256 test samples; not circuit identification or full PS04."}
    (HERE / "PS04_SHARING_PILOT.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
