"""Verification for arc_tinystories_w768_full_v1 (width768 2-seed full epoch)."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR64 = HERE.parent / "arc_tinystories_train64_v1"
PRIORWIDE = HERE.parent / "arc_tinystories_wide_v1"
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
SEEDS = (0, 1)
BATCH = 4096
UPDATES = 8192
EPOCH_WINDOWS = 33554432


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
    checks.append(("same64MiB TinyStories train prefix data metadata/baselines",
                   base["prefix_sha256"] == "3de351018966076ad64a13c14f26cd55b26f7d165f2d2e3f39ccb5691b396649" and
                   base["n_train_windows"] == 33554432 and
                   abs(base["baselines"]["context8_majority"]["test_eval"]["token_acc"] - 0.7266845703125) < 1e-12))

    rows = list(csv.DictReader((HERE / "arc_w768_arc_runs.csv").open(encoding="utf-8")))
    s = json.loads((HERE / "arc_w768_arc_summary.json").read_text(encoding="utf-8"))
    curves = json.loads((HERE / "arc_w768_arc_curves.json").read_text(encoding="utf-8"))
    checks.append(("ARC768 full-epoch rows2 seeds0,1", len(rows) == 2 and
                   tuple(sorted(int(r["seed"]) for r in rows)) == SEEDS))
    bad = []
    for r in rows:
        if (int(r["width"]) != 768 or int(r["batch"]) != BATCH or int(r["updates"]) != UPDATES or
                r["full_epoch"] != "True" or int(r["epoch_windows"]) != EPOCH_WINDOWS or
                r["codebook"] != "simplex15" or int(r["out_bits"]) != 15 or
                int(r["prep_steps"]) != 4 or int(r["horizon"]) != 19 or
                abs(float(r["sigma_scale"]) - 0.5) > 1e-12 or
                abs(float(r["sigma2"]) - 0.9375) > 1e-12 or
                abs(float(r["lr_hi"]) - 4e-4) > 1e-12 or abs(float(r["lr_lo"]) - 4e-5) > 1e-12 or
                int(r["params"]) != 768 * 768 or int(r["mac_per_prediction"]) != 19 * 768 * 768):
            bad.append((r["seed"], "protocol/accounting"))
        for tg in ("raw", "ema099", "ema0995"):
            for k in ("test_token_acc", "test_bpc", "val_token_acc", "val_bpc"):
                if not np.isfinite(float(r[f"{tg}_{k}"])):
                    bad.append((r["seed"], tg, k))
    checks.append(("ARC768 full-epoch protocol/accounting/finite", not bad))
    st = s["summary"]["768"]
    bad = []
    if st["n"] != 2 or not st["full_epoch"] or st["updates"] != UPDATES or st["batch"] != BATCH:
        bad.append("meta")
    for tg in ("raw", "ema099", "ema0995"):
        for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc"):
            vals = [float(r[f"{tg}_{metric}"]) for r in rows]
            if (abs(st[f"{tg}_{metric}_mean"] - float(np.mean(vals))) > 1e-12 or
                    abs(st[f"{tg}_{metric}_median"] - float(np.median(vals))) > 1e-12 or
                    abs(st[f"{tg}_{metric}_std"] - float(np.std(vals, ddof=1))) > 1e-12):
                bad.append((tg, metric))
    checks.append(("ARC768 summary matches runs.csv", not bad))
    checks.append(("ARC768 curves2x6 finite", len(curves) == 2 and
                   all(len(c["curve"]) == 6 and
                       all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"])
                       for c in curves)))

    trows = list(csv.DictReader((HERE / "arc_w768_tf_match_runs.csv").open(encoding="utf-8")))
    ts = json.loads((HERE / "arc_w768_tf_match_summary.json").read_text(encoding="utf-8"))
    tcurves = json.loads((HERE / "arc_w768_tf_match_curves.json").read_text(encoding="utf-8"))
    checks.append(("TF w768 rows2 seeds0,1", len(trows) == 2 and
                   tuple(sorted(int(r["seed"]) for r in trows)) == SEEDS))
    bad = []
    for r in trows:
        if (r["model"] != "TF_match_H19_w768" or int(r["batch"]) != BATCH or
                int(r["updates"]) != UPDATES or r["full_epoch"] != "True" or
                int(r["epoch_windows"]) != EPOCH_WINDOWS or int(r["params"]) != 588892 or
                int(r["mac_per_prediction"]) != 11227632 or r["bf16"] != "True" or
                abs(float(r["lr_hi"]) - 0.006) > 1e-12 or
                abs(float(r["lr_lo"]) - 0.0006) > 1e-12):
            bad.append((r["seed"], "protocol/accounting"))
    checks.append(("TF w768 full-epoch bf16 protocol/accounting", not bad))
    tst = ts["summary"]["TF_match_H19_w768"]
    bad = []
    for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc", "test_ce"):
        vals = [float(r[metric]) for r in trows]
        if (abs(tst[f"{metric}_mean"] - float(np.mean(vals))) > 1e-12 or
                abs(tst[f"{metric}_median"] - float(np.median(vals))) > 1e-12 or
                abs(tst[f"{metric}_std"] - float(np.std(vals, ddof=1))) > 1e-12):
            bad.append(metric)
    checks.append(("TF w768 summary matches runs.csv", not bad))
    checks.append(("TF w768 curves2x6 finite", len(tcurves) == 2 and
                   all(len(c["curve"]) == 6 and
                       all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"])
                       for c in tcurves)))
    checks.append(("TF w768 budget match within1% (588892/589824=0.9984x, "
                   "11227632/11206656=1.0019x)",
                   abs(588892 / (768 * 768) - 1) < 0.01 and
                   abs(11227632 / (19 * 768 * 768) - 1) < 0.01))

    # Results.
    checks.append(("ARC768 EMA.99 improves mean token+BPC vs raw, but paired token wins only1/2; "
                   "BPC wins2/2; EMA.995 token wins0/2 BPC2/2 -> EMA token help mixed",
                   st["ema099_test_token_acc_mean"] > st["raw_test_token_acc_mean"] and
                   st["ema099_test_bpc_mean"] < st["raw_test_bpc_mean"] and
                   st["ema_paired_wins_test_tok"] == 1 and
                   st["ema_paired_wins_test_bpc"] == 2 and
                   st["ema0995_vs_ema099_test_tok_wins"] == 0 and
                   st["ema0995_vs_ema099_test_bpc_wins"] == 2))
    ap = {int(r["seed"]): r for r in rows}
    tp = {int(r["seed"]): r for r in trows}
    tok_wins = sum(float(ap[k]["ema099_test_token_acc"]) > float(tp[k]["test_token_acc"]) for k in SEEDS)
    bpc_wins = sum(float(ap[k]["ema099_test_bpc"]) < float(tp[k]["test_bpc"]) for k in SEEDS)
    checks.append(("ARC768 EMA.99 beats matched TF w768 on token mean+paired2/2 (+0.58pt) "
                   "but loses BPC mean/paired0/2 (-0.0093) -> split, no overall matched win",
                   st["ema099_test_token_acc_mean"] > tst["test_token_acc_mean"] + 0.004 and
                   st["ema099_test_bpc_mean"] > tst["test_bpc_mean"] + 0.005 and
                   tok_wins == 2 and bpc_wins == 0))
    checks.append(("ARC768 raw also wins token2/2 vs TF but loses BPC",
                   st["raw_test_token_acc_mean"] > tst["test_token_acc_mean"] and
                   st["raw_test_bpc_mean"] > tst["test_bpc_mean"]))
    p384 = json.loads((PRIORWIDE / "arc_train64_wide_arc_w384_summary.json").read_text(encoding="utf-8"))["summary"]["384"]
    checks.append(("width768 sigma0.5 EMA.99 improves over width384 sigma0.5 n=3 "
                   "(0.6889/1.3615) by >1pt/>0.05 BPC at4x params/MAC",
                   st["ema099_test_token_acc_mean"] > p384["ema099_test_token_acc_mean"] + 0.01 and
                   st["ema099_test_bpc_mean"] < p384["ema099_test_bpc_mean"] - 0.05 and
                   st["params"] == 4 * p384["params"] and
                   st["mac_per_prediction"] == 4 * p384["mac_per_prediction"]))
    strong = list(csv.DictReader((PRIOR64 / "arc_train64_tf_strong_runs.csv").open(encoding="utf-8")))[0]
    checks.append(("ARC768 EMA beats prior strong H19 n1 (same32MiB data, 3x ARC256 budget: "
                   "0.6943/1.3096) on both means, but ARC768 uses3.0x its params/MAC",
                   st["ema099_test_token_acc_mean"] > float(strong["test_token_acc"]) + 0.005 and
                   st["ema099_test_bpc_mean"] < float(strong["test_bpc"]) - 0.01 and
                   abs(st["params"] / int(strong["params"]) - 3.015) < 0.02 and
                   abs(st["mac_per_prediction"] / int(strong["mac_per_prediction"]) - 2.996) < 0.02))
    checks.append(("context8 majority0.7267 still exceeds all neural models "
                   "(ARC768 EMA.99 0.7027, TF w768 0.6969, strong H19 0.6943)",
                   all(x < base["baselines"]["context8_majority"]["test_eval"]["token_acc"]
                       for x in (st["ema099_test_token_acc_mean"], tst["test_token_acc_mean"],
                                 float(strong["test_token_acc"])))))

    spj = json.loads((HERE / "speed_bench_w768.json").read_text(encoding="utf-8"))
    checks.append(("speed rows: ARC4, TF4, pairs2",
                   len(spj["arc"]) == 4 and len(spj["transformer"]) == 4 and
                   len(spj["pairs"]) == 2))
    bad = []
    for pair in spj["pairs"]:
        if abs(pair["tf_speedup_vs_arc"] - pair["arc_ms"] / pair["tf_ms"]) > 1e-12:
            bad.append(pair["batch"])
    checks.append(("speed ratios recompute exactly", not bad))
    checks.append(("fresh GPU speed: matched TF w768 >1.5x faster than ARC768 in both batches",
                   all(p["tf_speedup_vs_arc"] > 1.5 for p in spj["pairs"])))

    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    print("ARC768", round(st["raw_test_token_acc_mean"], 4), round(st["raw_test_bpc_mean"], 4),
          round(st["ema099_test_token_acc_mean"], 4), round(st["ema099_test_bpc_mean"], 4),
          round(st["ema0995_test_token_acc_mean"], 4), round(st["ema0995_test_bpc_mean"], 4))
    print("TFw768", round(tst["test_token_acc_mean"], 4), round(tst["test_bpc_mean"], 4))
    print("strongH19", strong["test_token_acc"], strong["test_bpc"])


if __name__ == "__main__":
    main()
