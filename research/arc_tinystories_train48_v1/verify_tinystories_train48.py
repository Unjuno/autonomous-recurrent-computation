"""Verification for arc_tinystories_train48_v1 (larger 48MiB train split)."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = HERE.parent / "arc_tinystories_train64_v1"
PRIOR_WIDE = HERE.parent / "arc_tinystories_wide_v1"
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
BATCH = 4096
UPDATES = 12288
EPOCH_WINDOWS = 50331648


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    eq = json.loads((HERE.parent / "arc_language_scale_v1" /
                     "core_equivalence.json").read_text(encoding="utf-8"))
    checks.append(("verified torch ARC backend equivalence reused (<=1.3e-15)", eq["pass"]))
    base = json.loads((HERE / "data_baselines.json").read_text(encoding="utf-8"))
    checks.append(("larger 48MiB-train split of same64MiB prefix metadata",
                   base["prefix_sha256"] == "3de351018966076ad64a13c14f26cd55b26f7d165f2d2e3f39ccb5691b396649" and
                   base["remote_full_bytes"] == 2227753162 and
                   base["prefix_bytes"] == 67108864 and base["train_chars"] == 50331656 and
                   base["val_chars"] == 8388608 and base["test_chars"] == 8388600 and
                   base["n_train_windows"] == 50331648 and base["n_val_windows"] == 8388600 and
                   base["n_test_windows"] == 8388592 and
                   base["epoch_updates"] == {"batch2048": 24576, "batch4096": 12288, "batch8192": 6144}))
    checks.append(("48MiB-split baselines: unigram test~0.18884/BPC3.62475, context8 majority0.72900",
                   abs(base["baselines"]["unigram"]["test_eval"]["token_acc"] - 0.1888427734375) < 1e-12 and
                   abs(base["baselines"]["unigram"]["test_eval"]["bpc_smoothed_unigram"] - 3.6247485027968227) < 1e-12 and
                   abs(base["baselines"]["context8_majority"]["test_eval"]["token_acc"] - 0.72900390625) < 1e-12 and
                   base["baselines"]["context8_majority"]["test_eval"]["n_contexts_seen"] == 1395068))

    rows = list(csv.DictReader((HERE / "arc_train48_arc_w384_runs.csv").open(encoding="utf-8")))
    s = json.loads((HERE / "arc_train48_arc_w384_summary.json").read_text(encoding="utf-8"))
    curves = json.loads((HERE / "arc_train48_arc_w384_curves.json").read_text(encoding="utf-8"))
    checks.append(("ARC48 rows1 seed0", len(rows) == 1 and int(rows[0]["seed"]) == 0))
    bad = []
    r = rows[0]
    if (int(r["width"]) != 384 or int(r["batch"]) != BATCH or int(r["updates"]) != UPDATES or
            r["full_epoch"] != "True" or int(r["epoch_windows"]) != EPOCH_WINDOWS or
            r["codebook"] != "simplex15" or int(r["out_bits"]) != 15 or
            int(r["prep_steps"]) != 4 or int(r["horizon"]) != 19 or
            abs(float(r["sigma_scale"]) - 0.5) > 1e-12 or
            abs(float(r["sigma2"]) - 0.9375) > 1e-12 or
            abs(float(r["lr_hi"]) - 1e-3) > 1e-12 or abs(float(r["lr_lo"]) - 1e-4) > 1e-12 or
            int(r["params"]) != 147456 or int(r["mac_per_prediction"]) != 2801664):
        bad.append("protocol/accounting")
    for tg in ("raw", "ema099", "ema0995"):
        for k in ("test_token_acc", "test_bpc", "val_token_acc", "val_bpc"):
            if not np.isfinite(float(r[f"{tg}_{k}"])):
                bad.append((tg, k))
    checks.append(("ARC48 full-epoch protocol/accounting/finite", not bad))
    st = s["summary"]["384"]
    bad = []
    if st["n"] != 1 or not st["full_epoch"] or st["updates"] != UPDATES or st["batch"] != BATCH:
        bad.append("meta")
    for tg in ("raw", "ema099", "ema0995"):
        for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc"):
            if abs(st[f"{tg}_{metric}_mean"] - float(r[f"{tg}_{metric}"])) > 1e-12:
                bad.append((tg, metric))
    checks.append(("ARC48 summary matches runs.csv", not bad))
    checks.append(("ARC48 curves 1x6 finite", len(curves) == 1 and
                   len(curves[0]["curve"]) == 6 and
                   all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in curves[0]["curve"])))

    trows = list(csv.DictReader((HERE / "arc_train48_tf_w384_runs.csv").open(encoding="utf-8")))
    tsum = json.loads((HERE / "arc_train48_tf_w384_summary.json").read_text(encoding="utf-8"))
    tcurves = json.loads((HERE / "arc_train48_tf_w384_curves.json").read_text(encoding="utf-8"))
    checks.append(("TF48 rows1 seed0", len(trows) == 1 and int(trows[0]["seed"]) == 0))
    tr = trows[0]
    checks.append(("TF48 full-epoch bf16 protocol/accounting/finite",
                   tr["model"] == "TF_match_H19_w384" and int(tr["batch"]) == BATCH and
                   int(tr["updates"]) == UPDATES and tr["full_epoch"] == "True" and
                   int(tr["epoch_windows"]) == EPOCH_WINDOWS and int(tr["params"]) == 147170 and
                   int(tr["mac_per_prediction"]) == 2815800 and tr["bf16"] == "True" and
                   abs(float(tr["lr_hi"]) - 0.012) < 1e-12 and
                   abs(float(tr["lr_lo"]) - 0.0012) < 1e-12 and
                   all(np.isfinite(float(tr[k])) for k in
                       ("test_token_acc", "test_bpc", "val_token_acc", "val_bpc"))))
    tst = tsum["summary"]["TF_match_H19_w384"]
    checks.append(("TF48 summary matches runs.csv and budget match within1%",
                   tst["n"] == 1 and
                   abs(tst["test_token_acc_mean"] - float(tr["test_token_acc"])) < 1e-12 and
                   abs(tst["test_bpc_mean"] - float(tr["test_bpc"])) < 1e-12 and
                   abs(147170 / 147456 - 1) < 0.01 and
                   abs(2815800 / 2801664 - 1) < 0.01 and
                   len(tcurves) == 1 and len(tcurves[0]["curve"]) == 6 and
                   all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in tcurves[0]["curve"])))

    # Prior references same data-family.
    p_arc = [r for r in csv.DictReader((PRIOR_WIDE / "arc_train64_wide_arc_w384_runs.csv").open(encoding="utf-8"))
             if int(r["seed"]) == 0][0]
    p_tf = list(csv.DictReader((PRIOR / "arc_train64_tf_w384_runs.csv").open(encoding="utf-8")))[0]
    strong = list(csv.DictReader((PRIOR / "arc_train64_tf_strong_runs.csv").open(encoding="utf-8")))[0]
    checks.append(("prior32MiB seed0 provenance/values for scaling comparison",
                   abs(float(p_arc["ema099_test_token_acc"]) - 0.6923828125) < 1e-12 and
                   abs(float(p_arc["ema099_test_bpc"]) - 1.3580996986346126) < 1e-8 and
                   abs(float(p_tf["test_token_acc"]) - 0.6778564453125) < 1e-12 and
                   abs(float(p_tf["test_bpc"]) - 1.3748510560537108) < 1e-8))

    # Results.
    checks.append(("ARC48 EMA improves raw1/1 both metrics; .995 slightly beats .99 mean both",
                   st["ema099_test_token_acc_mean"] > st["raw_test_token_acc_mean"] and
                   st["ema099_test_bpc_mean"] < st["raw_test_bpc_mean"] and
                   st["ema0995_test_token_acc_mean"] > st["ema099_test_token_acc_mean"] and
                   st["ema0995_test_bpc_mean"] < st["ema099_test_bpc_mean"]))
    checks.append(("ARC48 EMA.99 beats matched TF48 on both token and BPC (n=1, narrow)",
                   st["ema099_test_token_acc_mean"] > tst["test_token_acc_mean"] and
                   st["ema099_test_bpc_mean"] < tst["test_bpc_mean"] and
                   st["ema099_test_token_acc_mean"] - tst["test_token_acc_mean"] > 0.004 and
                   tst["test_bpc_mean"] - st["ema099_test_bpc_mean"] > 0.002))
    checks.append(("ARC48 raw beats TF48 token but loses BPC -> EMA required both-metric win",
                   st["raw_test_token_acc_mean"] > tst["test_token_acc_mean"] and
                   st["raw_test_bpc_mean"] > tst["test_bpc_mean"]))
    checks.append(("larger48MiB slice helps TF w384 more than ARC384 vs prior32MiB seed0: "
                   "TF +0.8pt/-0.017BPC, ARC token -0.2pt/BPC -0.003, margin shrinks",
                   float(tr["test_token_acc"]) > float(p_tf["test_token_acc"]) + 0.005 and
                   float(tr["test_bpc"]) < float(p_tf["test_bpc"]) - 0.01 and
                   st["ema099_test_token_acc_mean"] < float(p_arc["ema099_test_token_acc"]) and
                   st["ema099_test_bpc_mean"] < float(p_arc["ema099_test_bpc"]) and
                   (st["ema099_test_token_acc_mean"] - tst["test_token_acc_mean"]) <
                   (float(p_arc["ema099_test_token_acc"]) - float(p_tf["test_token_acc"]))))
    checks.append(("prior strong H19 n1 still beats ARC48 EMA on both token+BPC",
                   float(strong["test_token_acc"]) > st["ema0995_test_token_acc_mean"] and
                   float(strong["test_bpc"]) < st["ema0995_test_bpc_mean"]))
    checks.append(("context8 majority0.7290 still above all neural models",
                   all(x < base["baselines"]["context8_majority"]["test_eval"]["token_acc"]
                       for x in (float(strong["test_token_acc"]),
                                 st["ema0995_test_token_acc_mean"], tst["test_token_acc_mean"]))))

    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    print("ARC48", round(st["raw_test_token_acc_mean"], 4), round(st["raw_test_bpc_mean"], 4),
          round(st["ema099_test_token_acc_mean"], 4), round(st["ema099_test_bpc_mean"], 4),
          round(st["ema0995_test_token_acc_mean"], 4), round(st["ema0995_test_bpc_mean"], 4))
    print("TF48", round(tst["test_token_acc_mean"], 4), round(tst["test_bpc_mean"], 4))


if __name__ == "__main__":
    main()
