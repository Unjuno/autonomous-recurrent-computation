"""Combine reused published train48 seed0 ARC/TF rows+curves with new seeds1,2."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "arc_tinystories_train48_v1"
ARC_TAG = "scale48_arc_w384"
TF_TAG = "scale48_tf_w384"
TF_MODEL = "TF_match_H19_w384"


def combine_rows(prior_path, new_path):
    prior = list(csv.DictReader(prior_path.open(encoding="utf-8")))
    new = list(csv.DictReader(new_path.open(encoding="utf-8")))
    assert len(prior) == 1 and int(prior[0]["seed"]) == 0
    assert sorted(int(r["seed"]) for r in new) == [1, 2]
    assert list(prior[0].keys()) == list(new[0].keys())
    rows = sorted(prior + new, key=lambda r: int(r["seed"]))
    with new_path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    return rows


def combine_curves(prior_path, new_path):
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    new = json.loads(new_path.read_text(encoding="utf-8"))
    curves = sorted(prior + new, key=lambda c: int(c["seed"]))
    new_path.write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8")
    return curves


def main():
    # ARC
    rows = combine_rows(PRIOR / "arc_train48_arc_w384_runs.csv",
                        HERE / f"arc_{ARC_TAG}_runs.csv")
    combine_curves(PRIOR / "arc_train48_arc_w384_curves.json",
                   HERE / f"arc_{ARC_TAG}_curves.json")
    s = json.loads((HERE / f"arc_{ARC_TAG}_summary.json").read_text(encoding="utf-8"))
    c = dict(s["summary"]["384"])
    c["n"] = 3
    for tg in ("raw", "ema099", "ema0995"):
        for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc"):
            vals = [float(r[f"{tg}_{metric}"]) for r in rows]
            c[f"{tg}_{metric}_mean"] = float(np.mean(vals))
            c[f"{tg}_{metric}_std"] = float(np.std(vals, ddof=1))
            c[f"{tg}_{metric}_median"] = float(np.median(vals))
    c["ema_paired_wins_test_tok"] = sum(
        float(r["ema099_test_token_acc"]) > float(r["raw_test_token_acc"]) for r in rows)
    c["ema_paired_wins_test_bpc"] = sum(
        float(r["ema099_test_bpc"]) < float(r["raw_test_bpc"]) for r in rows)
    c["ema995_paired_wins_test_tok"] = sum(
        float(r["ema0995_test_token_acc"]) > float(r["raw_test_token_acc"]) for r in rows)
    c["ema995_paired_wins_test_bpc"] = sum(
        float(r["ema0995_test_bpc"]) < float(r["raw_test_bpc"]) for r in rows)
    c["ema0995_vs_ema099_test_tok_wins"] = sum(
        float(r["ema0995_test_token_acc"]) > float(r["ema099_test_token_acc"]) for r in rows)
    c["ema0995_vs_ema099_test_bpc_wins"] = sum(
        float(r["ema0995_test_bpc"]) < float(r["ema099_test_bpc"]) for r in rows)
    s["summary"]["384"] = c
    s["seeds"] = [0, 1, 2]
    s["description"] = (
        "Pure Original ARC on larger 48MiB train split of 64MiB TinyStories V2 train prefix, "
        "full epoch; width=384, seeds0-2 (seed0 reused from published arc_tinystories_train48_v1, "
        "seeds1,2 newly trained here), batch=4096, updates=12288, codebook=simplex15 (15 bits), "
        "prep=4, horizon=19, sigma_scale=0.5, lr=0.001->0.0001, raw vs EMA099 vs EMA0995."
    )
    (HERE / f"arc_{ARC_TAG}_summary.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8")

    # TF
    trows = combine_rows(PRIOR / "arc_train48_tf_w384_runs.csv",
                         HERE / f"arc_{TF_TAG}_runs.csv")
    combine_curves(PRIOR / "arc_train48_tf_w384_curves.json",
                   HERE / f"arc_{TF_TAG}_curves.json")
    ts = json.loads((HERE / f"arc_{TF_TAG}_summary.json").read_text(encoding="utf-8"))
    tc = dict(ts["summary"][TF_MODEL])
    tc["n"] = 3
    for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc", "test_ce"):
        vals = [float(r[metric]) for r in trows]
        tc[f"{metric}_mean"] = float(np.mean(vals))
        tc[f"{metric}_std"] = float(np.std(vals, ddof=1))
        tc[f"{metric}_median"] = float(np.median(vals))
    ts["summary"][TF_MODEL] = tc
    ts["seeds"] = [0, 1, 2]
    ts["description"] = (
        "GPT-style Transformer baseline on larger 48MiB train split of 64MiB TinyStories V2 train "
        "prefix full epoch (bf16 train, FP32 eval); seed0 reused from published "
        "arc_tinystories_train48_v1 (same data/config), seeds1,2 newly trained here; "
        "batch=4096, updates=12288, lr=0.012->0.0012, wd=0.01."
    )
    (HERE / f"arc_{TF_TAG}_summary.json").write_text(json.dumps(ts, indent=2) + "\n", encoding="utf-8")
    print("ARC48 n3", round(c["ema099_test_token_acc_mean"], 6), round(c["ema099_test_bpc_mean"], 6),
          "wins", c["ema_paired_wins_test_tok"], c["ema_paired_wins_test_bpc"])
    print("TF48 n3", round(tc["test_token_acc_mean"], 6), round(tc["test_bpc_mean"], 6))


if __name__ == "__main__":
    main()
