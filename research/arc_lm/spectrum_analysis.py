"""Spectral analysis of the compliant ARC language sweep: raw spectra + Spearman correlations.

Descriptive only: n = 5 seeds, so any correlation is weak evidence.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TAGS = [f"arc_compliant_ctx2_maxmin10_mse_s{i}" for i in range(5)]
FEATURES = ("spectral_norm", "min_singular", "condition_number", "effective_rank", "stable_rank", "frobenius")
TARGETS = ("token_acc_val", "token_acc_test", "bpc_val", "bpc_test")


def ranks(v):
    order = np.argsort(np.argsort(v, kind="stable"), kind="stable")
    return order.astype(np.float64)


def spearman(a, b):
    ra, rb = ranks(np.asarray(a)), ranks(np.asarray(b))
    ra -= ra.mean(); rb -= rb.mean()
    den = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / den) if den > 0 else 0.0


def main():
    recs = [json.loads((RESULTS / f"{t}.json").read_text(encoding="utf-8")) for t in TAGS]
    rows = []
    for tag, r in zip(TAGS, recs):
        sp = r["spectrum"]
        rows.append({
            "tag": tag, "seed": r["seed"],
            "token_acc_val": r["val"]["token_acc"], "token_acc_test": r["test"]["token_acc"],
            "bpc_val": r["val"]["bpc_sigma2_0.5"], "bpc_test": r["test"]["bpc_sigma2_0.5"],
            "bit_mse_val": r["val"]["bit_mse"],
            **{k: sp[k] for k in FEATURES},
            "singular_values": sp["singular_values"],
        })
    corr = {f: {tg: spearman([r[f] for r in rows], [r[tg] for r in rows]) for tg in TARGETS} for f in FEATURES}
    out = {
        "study": "spectrum_analysis_compliant_v1", "n": len(rows),
        "features": list(FEATURES), "targets": list(TARGETS),
        "spearman": corr, "rows": rows,
        "limits": "n=5 single protocol (ctx2, max-min 10-bit, MSE, 5,000 steps); descriptive correlation only, no causal or predictive claim.",
    }
    (RESULTS / "spectrum_sweep.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"n": out["n"], "spearman": corr,
                      "token_acc_val_per_seed": [round(r["token_acc_val"], 4) for r in rows],
                      "bpc_val_per_seed": [round(r["bpc_val"], 4) for r in rows]}, indent=2))


if __name__ == "__main__":
    main()
