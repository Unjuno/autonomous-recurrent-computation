"""Spectral diagnostic of learned phase-comm models.

For trained and control models, run 64 steps on test initial states and measure
the fraction of non-DC temporal-FFT power at the task-relevant periodic bins
(period 4 -> bin 16 of T=64; period 8 -> bin 8). A model relying on a periodic
phase-multiplexed internal loop might concentrate power there; a broadly
distributed/generic solution might not. Diagnostic only; no training.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from arc.core import activation  # noqa: E402
from phase_comm_learning import draw, init_weight  # noqa: E402

T = 64


def spectrum(w, x, t=T):
    h = x.copy()
    hs = []
    for _ in range(t):
        h, _ = activation(h @ w.T)
        hs.append(h.copy())
    hs = np.array(hs)  # (T, B, N)
    hs = hs - hs.mean(axis=0, keepdims=True)
    f = np.fft.rfft(hs, axis=0)
    p = (np.abs(f) ** 2)  # (T//2+1, B, N)
    p = p.mean(axis=(1, 2))
    total = p[1:].sum()
    frac = p / total if total > 0 else p * 0
    return frac


def summarize(fr):
    # bins of T=64: k=1..32; period = T/k
    def at_period(per):
        k = round(T / per)
        return float(fr[k])
    top_idx = np.argsort(fr[1:])[::-1][:5] + 1
    return {
        "period4_bin16_frac": at_period(4),
        "period8_bin8_frac": at_period(8),
        "period2_bin32_frac": at_period(2),
        "period16_bin4_frac": at_period(16),
        "top_bins": [{"bin": int(k), "period": round(T / int(k), 3), "frac": float(fr[k])} for k in top_idx],
    }


def main():
    seeds = [8501, 8502, 8503, 8504, 8505]
    files = {
        "cosine": "phase_comm_explore12k_cos_weights.npz",
        "constant": "phase_comm_explore12k_weights.npz",
        "squares": "phase_comm_control_squares_weights.npz",
        "permuted": "phase_comm_control_permuted_weights.npz",
        "irregular": "phase_comm_irregular_cos_weights.npz",
        "retention": "phase_comm_control_retention_weights.npz",
    }
    all_res = {}
    for seed in seeds:
        x = draw(seed, 56)["test"][0][:512]
        models = {"untrained_init": init_weight(56, seed)}
        for name, fn in files.items():
            p = HERE / fn
            if p.exists():
                z = np.load(p)
                key = [k for k in z.files if k.endswith(f"_s{seed}")]
                if key:
                    models[name] = z[key[0]]
        all_res[str(seed)] = {name: summarize(spectrum(w, x)) for name, w in models.items()}
        print(seed, {name: round(v["period4_bin16_frac"], 3) for name, v in all_res[str(seed)].items()},
              "p8", {name: round(v["period8_bin8_frac"], 3) for name, v in all_res[str(seed)].items()})
    agg = {}
    names = sorted({n for d in all_res.values() for n in d})
    for n in names:
        vals4 = [d[n]["period4_bin16_frac"] for d in all_res.values() if n in d]
        vals8 = [d[n]["period8_bin8_frac"] for d in all_res.values() if n in d]
        agg[n] = {"n": len(vals4), "mean_period4_frac": float(np.mean(vals4)),
                  "mean_period8_frac": float(np.mean(vals8)),
                  "max_period4_frac": float(np.max(vals4)), "max_period8_frac": float(np.max(vals8))}
    out = {"seeds": seeds, "T": T, "batch": 512, "models_mean": agg, "per_seed": all_res,
           "limits": "Free-evolution spectral diagnostic only; period-4/8 power is neither necessary nor sufficient for causal phase multiplexing."}
    (HERE / "phase_comm_spectrum_results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
