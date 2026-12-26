"""PS04 sharing proxy on confirmation seeds (20 seeds per group, zero new learning)."""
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
    return {"u2": u * u, "v2": v * v, "w2": w * w, "uv": u * v,
            "half_uv_square": .5 * (u + v) ** 2, "u2+v2": u * u + v * v, "u4": u ** 4}[kind]


GROUPS = {
    "independent": ("ps02_confirm20_weights.npz", "joint_{seed}", "independent", list(range(8801, 8821))),
    "common": ("ps02_confirm20_groups_weights.npz", "common_joint_{seed}", "common", list(range(8901, 8921))),
    "heterogeneous": ("ps02_confirm20_groups_weights.npz", "heterogeneous_joint_{seed}", "heterogeneous", list(range(8901, 8921))),
}
TARGETS = {"independent": ["u2", "v2", "w2"], "common": ["half_uv_square", "uv", "u2+v2"],
           "heterogeneous": ["u2", "uv", "u4"]}
TIMES = [1, 3, 5]
internal = [j for j in range(28) if j not in (0, 1, 2, 12, 13)]
KTOP = 4


def analyze(z, keyfmt, seeds, group):
    kinds = TARGETS[group]
    ov = {f"{a}_{b}": [] for a, b in ((0, 1), (0, 2), (1, 2))}
    shared_counts = []
    for seed in seeds:
        w = z[keyfmt.format(seed=seed)]
        sp = draw(seed, 28)
        x_tr, ut, vt, wt = sp["train"]
        x, u, v, wv = sp["test"]
        n = 256
        x, u, v, wv = x[:n], u[:n], v[:n], wv[:n]
        var = [float(np.var(target(kinds[k], ut, vt, wt))) for k in range(3)]
        iv = [1.0 / max(z0, 1e-12) for z0 in var]
        def errs(ww):
            out = rollout(x, ww, 8)
            return np.array([float(np.mean((out[:, TIMES[k]] - target(kinds[k], u, v, wv)) ** 2)) * iv[k] for k in range(3)])
        base = errs(w)
        sens = np.zeros((len(internal), 3))
        for i, j in enumerate(internal):
            wp = w.copy(); wp[:, j] = 0.0
            sens[i] = errs(wp) - base
        tops = []
        for k in range(3):
            idx = np.argsort(sens[:, k])[-KTOP:][::-1]
            tops.append(set(internal[i] for i in idx))
        for a, b in ((0, 1), (0, 2), (1, 2)):
            inter = len(tops[a] & tops[b]); union = len(tops[a] | tops[b])
            ov[f"{a}_{b}"].append(inter / union if union else 0.0)
        shared_counts.append(len((tops[0] & tops[1]) | (tops[0] & tops[2]) | (tops[1] & tops[2])))
    return {k: {"mean_jaccard": float(np.mean(v)), "std_jaccard": float(np.std(v, ddof=1))} for k, v in ov.items()}, float(np.mean(shared_counts))


def main():
    out = {"study": "ps04_sharing_confirm", "width": 28, "top_k": KTOP, "groups": {}}
    for group, (fn, keyfmt, tgt, seeds) in GROUPS.items():
        z = np.load(HERE / fn)
        ov, sc = analyze(z, keyfmt, seeds, group)
        out["groups"][group] = {"n": len(seeds), "overlaps": ov, "mean_unique_shared_top_coords": sc}
        print(group, ov, "shared coords", sc)
    (HERE / "PS04_SHARING_CONFIRM.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
