"""Combine reused published seed0 TF-w384 row/curve with new seeds1,2."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "arc_tinystories_train64_v1"
TAG = "train64_wide_tf_w384"
MODEL = "TF_match_H19_w384"


def main():
    prior_rows = list(csv.DictReader((PRIOR / "arc_train64_tf_w384_runs.csv").open(encoding="utf-8")))
    new_rows = list(csv.DictReader((HERE / f"arc_{TAG}_runs.csv").open(encoding="utf-8")))
    assert len(prior_rows) == 1 and int(prior_rows[0]["seed"]) == 0
    assert sorted(int(r["seed"]) for r in new_rows) == [1, 2]
    rows = sorted(prior_rows + new_rows, key=lambda r: int(r["seed"]))
    # Sanity: same protocol/accounting across the reused seed0 and new seeds.
    for r in rows:
        assert r["model"] == MODEL and int(r["batch"]) == 4096 and int(r["updates"]) == 8192
        assert int(r["params"]) == 147170 and int(r["mac_per_prediction"]) == 2815800
        assert r["bf16"] == "True" and r["full_epoch"] == "True"
        assert int(r["epoch_windows"]) == 33554432
    with (HERE / f"arc_{TAG}_runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    prior_curves = json.loads((PRIOR / "arc_train64_tf_w384_curves.json").read_text(encoding="utf-8"))
    new_curves = json.loads((HERE / f"arc_{TAG}_curves.json").read_text(encoding="utf-8"))
    curves = sorted(prior_curves + new_curves, key=lambda c: int(c["seed"]))
    (HERE / f"arc_{TAG}_curves.json").write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8")
    old = json.loads((HERE / f"arc_{TAG}_summary.json").read_text(encoding="utf-8"))
    c = {"n": len(rows), "params": int(rows[0]["params"]),
         "mac_per_prediction": int(rows[0]["mac_per_prediction"]),
         "target_budget": rows[0]["target_budget"], "L_padded": int(rows[0]["L_padded"]),
         "batch": int(rows[0]["batch"]), "updates": int(rows[0]["updates"]),
         "epoch_windows": int(rows[0]["epoch_windows"]), "full_epoch": True}
    for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc", "test_ce"):
        vals = [float(r[metric]) for r in rows]
        c[f"{metric}_mean"] = float(np.mean(vals))
        c[f"{metric}_std"] = float(np.std(vals, ddof=1))
        c[f"{metric}_median"] = float(np.median(vals))
    old["summary"][MODEL] = c
    old["seeds"] = [0, 1, 2]
    old["description"] = (
        "GPT-style Transformer baseline on 64MiB TinyStories V2 train prefix full epoch "
        "(bf16 train, FP32 eval); seed0 reused from published arc_tinystories_train64_v1 "
        "(same data/config), seeds1,2 newly trained in arc_tinystories_wide_v1; "
        "batch=4096, updates=8192, lr=0.012->0.0012, wd=0.01."
    )
    (HERE / f"arc_{TAG}_summary.json").write_text(json.dumps(old, indent=2) + "\n", encoding="utf-8")
    print("combined", len(rows), "rows; test tok", round(c["test_token_acc_mean"], 6),
          "bpc", round(c["test_bpc_mean"], 6))


if __name__ == "__main__":
    main()
