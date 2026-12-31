"""Aggregate seed0 + seed1 next128MiB 20MiB-train full-epoch results."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def load_rows(paths):
    rows = []
    for p in paths:
        rows.extend(list(csv.DictReader((HERE / p).open(encoding="utf-8"))))
    return rows


def stats(vals):
    a = np.array(vals, dtype=np.float64)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "values": [float(x) for x in a]}


def main():
    arc = load_rows(["arc_n128_arc1024_runs.csv", "arc_n128_s1_arc1024_runs.csv"])
    match = load_rows(["arc_n128_match1024_runs.csv", "arc_n128_s1_match1024_runs.csv"])
    strong = load_rows(["arc_n128_strong1024_runs.csv", "arc_n128_s1_strong1024_runs.csv"])
    arc.sort(key=lambda r: int(r["seed"]))
    match.sort(key=lambda r: int(r["seed"]))
    strong.sort(key=lambda r: int(r["seed"]))
    out = {"study": "arc_tinystories_next128_multiseed", "seeds": [0, 1],
           "batch": 4096, "updates": 5120, "epoch_windows": 20971520, "full_epoch": True,
           "models": {}}
    for name, rows, fields in (
        ("arc1024", arc, [("raw", "test", "raw_test_token_acc", "raw_test_bpc"),
                          ("raw", "val", "raw_val_token_acc", "raw_val_bpc"),
                          ("ema099", "test", "ema099_test_token_acc", "ema099_test_bpc"),
                          ("ema0995", "test", "ema0995_test_token_acc", "ema0995_test_bpc")]),
        ("TF_match_H19_w1024", match, [("tf", "test", "test_token_acc", "test_bpc"),
                                       ("tf", "val", "val_token_acc", "val_bpc")]),
        ("TF_strong_H19_w1024_lr2", strong, [("tf", "test", "test_token_acc", "test_bpc"),
                                             ("tf", "val", "val_token_acc", "val_bpc")]),
    ):
        m = {"n": len(rows), "params": int(rows[0]["params"]),
             "mac_per_prediction": int(rows[0]["mac_per_prediction"]), "metrics": {}}
        for tag, split, tk, bk in fields:
            m["metrics"][f"{tag}_{split}_token_acc"] = stats([float(r[tk]) for r in rows])
            m["metrics"][f"{tag}_{split}_bpc"] = stats([float(r[bk]) for r in rows])
        out["models"][name] = m
    # paired comparisons
    comp = {}
    for other_name, other_rows, tk, bk in (
        ("TF_match_H19_w1024", match, "test_token_acc", "test_bpc"),
        ("TF_strong_H19_w1024_lr2", strong, "test_token_acc", "test_bpc"),
    ):
        tok_wins = sum(float(o[tk]) > float(a["ema0995_test_token_acc"])
                       for a, o in zip(arc, other_rows))
        bpc_wins = sum(float(o[bk]) < float(a["ema0995_test_bpc"])
                       for a, o in zip(arc, other_rows))
        comp[f"{other_name}_vs_ARC_EMA995"] = {
            "other_test_token_wins_of_2": tok_wins,
            "other_test_bpc_wins_of_2": bpc_wins,
            "arc_ema995_token_mean": stats([float(a["ema0995_test_token_acc"]) for a in arc])["mean"],
            "other_token_mean": stats([float(o[tk]) for o in other_rows])["mean"],
            "arc_ema995_bpc_mean": stats([float(a["ema0995_test_bpc"]) for a in arc])["mean"],
            "other_bpc_mean": stats([float(o[bk]) for o in other_rows])["mean"],
        }
    out["comparisons"] = comp
    (HERE / "next128_multiseed_summary.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
