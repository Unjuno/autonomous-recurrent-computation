"""PS03 confirmation: free-evolution spectral diagnostic on 20 pre-registered cosine models.

Uses phase_comm_confirm_cos_weights.npz seeds 8601-8620 and compares to untrained
initializations, T=64, batch 512, period-4 bin16 and period-8 bin8 non-DC power fractions.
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
from phase_comm_learning import draw, init_weight  # noqa: E402
from phase_comm_spectrum import spectrum, summarize  # noqa: E402

SEEDS = list(range(8601, 8621))


def main():
    z = np.load(HERE / "phase_comm_confirm_cos_weights.npz")
    per = {}
    for seed in SEEDS:
        x = draw(seed, 56)["test"][0][:512]
        models = {"cosine": z[f"w56_s{seed}"], "untrained_init": init_weight(56, seed)}
        per[str(seed)] = {name: summarize(spectrum(w, x)) for name, w in models.items()}
    agg = {}
    for name in ("cosine", "untrained_init"):
        v4 = [per[str(s)][name]["period4_bin16_frac"] for s in SEEDS]
        v8 = [per[str(s)][name]["period8_bin8_frac"] for s in SEEDS]
        agg[name] = {"n": len(SEEDS), "mean_period4_frac": float(np.mean(v4)),
                     "mean_period8_frac": float(np.mean(v8)),
                     "max_period4_frac": float(np.max(v4)), "max_period8_frac": float(np.max(v8))}
    out = {"study": "phase_comm_spectrum_confirm", "seeds": SEEDS, "T": 64, "batch": 512,
           "models_mean": agg, "per_seed": per,
           "limits": "Free-evolution spectral diagnostic only; period-4/8 power is neither necessary nor sufficient for causal phase multiplexing."}
    (HERE / "phase_comm_spectrum_confirm_results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
