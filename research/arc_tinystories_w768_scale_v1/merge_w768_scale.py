"""Merge prior published width768 seeds0,1 with new seed2 (ARC and matched TF)."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "arc_tinystories_w768_full_v1"
ARC_TAG = "w768_scale_arc"
TF_TAG = "w768_scale_tf_match"
TF_MODEL = "TF_match_H19_w768"


def combine(prior_path, new_path):
    prior = list(csv.DictReader(prior_path.open(encoding="utf-8")))
    new = list(csv.DictReader(new_path.open(encoding="utf-8")))
    assert sorted(int(r["seed"]) for r in prior) == [0, 1]
    assert len(new) == 1 and int(new[0]["seed"]) == 2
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
    rows = combine(PRIOR / "arc_w768_arc_runs.csv", HERE / f"arc_{ARC_TAG}_runs.csv")
    combine_curves(PRIOR / "arc_w768_arc_curves.json", HERE / f"arc_{ARC_TAG}_curves.json")
    s = json.loads((HERE / f"arc_{ARC_TAG}_summary.json").read_text(encoding="utf-8"))
    c = dict(s["summary"]["768"])
    c["n"] = 3
    for tg in ("raw", "ema099", "ema0995"):
        for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc"):
            vals = [float(r[f"{tg}_{metric}"]) for r in rows]
            c[f"{tg}_{metric}_mean"] = float(np.mean(vals))
            c[f"{tg}_{metric}_std"] = float(np.std(vals, ddof=1))
            c[f"{tg}_{metric}_median"] = float(np.median(vals))
    for name, a, b in (
        ("ema_paired_wins_test_tok", "ema099_test_token_acc", "raw_test_token_acc"),
        ("ema_paired_wins_test_bpc", "ema099_test_bpc", "raw_test_bpc"),
        ("ema995_paired_wins_test_tok", "ema0995_test_token_acc", "raw_test_token_acc"),
        ("ema995_paired_wins_test_bpc", "ema0995_test_bpc", "raw_test_bpc"),
    ):
        if "bpc" in name:
            c[name] = sum(float(r[a]) < float(r[b]) for r in rows)
        else:
            c[name] = sum(float(r[a]) > float(r[b]) for r in rows)
    c["ema0995_vs_ema099_test_tok_wins"] = sum(
        float(r["ema0995_test_token_acc"]) > float(r["ema099_test_token_acc"]) for r in rows)
    c["ema0995_vs_ema099_test_bpc_wins"] = sum(
        float(r["ema0995_test_bpc"]) < float(r["ema099_test_bpc"]) for r in rows)
    s["summary"]["768"] = c
    s["seeds"] = [0, 1, 2]
    s["description"] = (
        "Pure Original ARC on 64MiB TinyStories V2 train prefix full epoch; width=768, "
        "seeds0,1 reused from published arc_tinystories_w768_full_v1 (original FP32 backend), "
        "seed2 newly trained with exact-equivalent fast phi backend; batch=4096, updates=8192, "
        "codebook=simplex15 (15 bits), prep=4, horizon=19, sigma_scale=0.5, lr=0.0004->0.00004, "
        "raw vs EMA099 vs EMA0995."
    )
    (HERE / f"arc_{ARC_TAG}_summary.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8")

    trows = combine(PRIOR / "arc_w768_tf_match_runs.csv", HERE / f"arc_{TF_TAG}_runs.csv")
    combine_curves(PRIOR / "arc_w768_tf_match_curves.json", HERE / f"arc_{TF_TAG}_curves.json")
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
        "GPT-style Transformer baseline on 64MiB TinyStories V2 train prefix full epoch "
        "(bf16 train, FP32 eval); seed0,1 reused from published arc_tinystories_w768_full_v1, "
        "seed2 newly trained here; batch=4096, updates=8192, lr=0.006->0.0006, wd=0.01."
    )
    (HERE / f"arc_{TF_TAG}_summary.json").write_text(json.dumps(ts, indent=2) + "\n", encoding="utf-8")
    print("ARC768 n3", {k: round(c[k], 6) for k in
                         ("raw_test_token_acc_mean", "raw_test_bpc_mean",
                          "ema099_test_token_acc_mean", "ema099_test_bpc_mean",
                          "ema0995_test_token_acc_mean", "ema0995_test_bpc_mean")})
    print("TFw768 n3", round(tc["test_token_acc_mean"], 6), round(tc["test_bpc_mean"], 6))


if __name__ == "__main__":
    main()
