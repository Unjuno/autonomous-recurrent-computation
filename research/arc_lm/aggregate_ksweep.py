"""Aggregate the k-step sweep results (ctx4 + NLL + k in {2,3}, 3 seeds each).

Run after the k2/k3 runs finish:
    python research\\arc_lm\\aggregate_ksweep.py
Writes results/ctx4_nll_k2_3seed_aggregate.json and
results/ctx4_nll_k3_3seed_aggregate.json (missing seeds are reported and
excluded from the mean with a note).
"""
from __future__ import annotations
import json, statistics
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
SEEDS = (0, 1, 2)


def ms(vals):
    vals = [v for v in vals if v == v]  # drop NaN
    if not vals:
        return {"per_seed": [], "mean": None, "std": None, "n": 0}
    return {
        "per_seed": [float(v) for v in vals],
        "mean": float(statistics.mean(vals)),
        "std": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
        "n": len(vals),
    }


def main():
    for k in (2, 3):
        recs, missing = [], []
        for s in SEEDS:
            p = RESULTS / f"arc_compliant_ctx4_maxmin10_nll_k{k}_s{s}.json"
            if p.is_file():
                recs.append(json.loads(p.read_text(encoding="utf-8")))
            else:
                missing.append(s)
        if not recs:
            print(f"k={k}: no results yet (missing seeds {missing}); skipped")
            continue
        first = recs[0]
        protocol_ok = all(
            r.get("context") == 4 and r.get("n_bits") == 10 and r.get("k_steps") == k
            and r.get("arc_steps") == k * 10 and r.get("objective") == "nll"
            and r.get("sigma2") == 0.5 and r.get("params") == 69680
            and r.get("readout_times") == list(range(k - 1, k * 10, k))
            for r in recs
        )
        out = {
            "study": "ctx4_nll_ksweep_aggregate",
            "k_steps": k,
            "seeds_present": [r["seed"] for r in recs],
            "seeds_missing": missing,
            "protocol_check": {
                "context4_bits10_nll_sigma2_0.5_params69680_readout_every_k": bool(protocol_ok),
                "arc_steps": first.get("arc_steps"),
                "readout_times": first.get("readout_times"),
            },
            "val": {
                "token_acc": ms([r["val"]["token_acc"] for r in recs]),
                "bit_mse": ms([r["val"]["bit_mse"] for r in recs]),
                "bpc_sigma2_0.5": ms([r["val"]["bpc_sigma2_0.5"] for r in recs]),
            },
            "test": {
                "token_acc": ms([r["test"]["token_acc"] for r in recs]),
                "bit_mse": ms([r["test"]["bit_mse"] for r in recs]),
                "bpc_sigma2_0.5": ms([r["test"]["bpc_sigma2_0.5"] for r in recs]),
            },
            "reference_k1_3seed": {"token_acc_val": 0.3490, "token_acc_val_std": 0.0045,
                                   "bpc_val": 4.170, "bpc_val_std": 0.018},
            "limits": (f"{len(recs)} seeds of context 4 + token NLL + k_steps {k} "
                       "(k*10 synchronous kernel updates, readout every k steps), max-min 10-bit, "
                       "5,000 steps, single protocol, descriptive only."),
        }
        (RESULTS / f"ctx4_nll_k{k}_3seed_aggregate.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"k": k, "seeds": out["seeds_present"], "missing": missing,
                          "protocol_ok": protocol_ok,
                          "val_token_acc": out["val"]["token_acc"],
                          "val_bpc": out["val"]["bpc_sigma2_0.5"]}, indent=2))


if __name__ == "__main__":
    main()
