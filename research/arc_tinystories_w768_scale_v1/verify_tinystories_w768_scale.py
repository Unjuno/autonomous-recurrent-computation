"""Verification for arc_tinystories_w768_scale_v1 (width768 n=3 + strong + pilots)."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = HERE.parent / "arc_tinystories_w768_full_v1"
PRIORWIDE = HERE.parent / "arc_tinystories_wide_v1"
PRIORSCALE = HERE.parent / "arc_tinystories_scale_wide_v1"
PRIOR48 = HERE.parent / "arc_tinystories_train48_v1"
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
SEEDS = (0, 1, 2)
BATCH = 4096
UPDATES = 8192
EPOCH_WINDOWS = 33554432


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    eq = json.loads((HERE / "fast_backend_equivalence.json").read_text(encoding="utf-8"))
    checks.append(("fast custom-phi backend equals verified arc_core_torch (fwd/loss/grad <=1e-12)",
                   eq["pass"] and eq["forward_max_abs_diff"] <= 1e-12 and
                   eq["nll_loss_abs_diff"] <= 1e-12 and eq["nll_grad_max_abs_diff"] <= 1e-10))
    base64 = json.loads((HERE / "data_baselines_train64.json").read_text(encoding="utf-8"))
    base48 = json.loads((HERE / "data_baselines_train48.json").read_text(encoding="utf-8"))
    checks.append(("same64MiB prefix data metadata for train64 and train48 splits + baselines",
                   base64["prefix_sha256"] == base48["prefix_sha256"] ==
                   "3de351018966076ad64a13c14f26cd55b26f7d165f2d2e3f39ccb5691b396649" and
                   base64["n_train_windows"] == 33554432 and base48["n_train_windows"] == 50331648 and
                   abs(base64["baselines"]["context8_majority"]["test_eval"]["token_acc"] - 0.7266845703125) < 1e-12 and
                   abs(base48["baselines"]["context8_majority"]["test_eval"]["token_acc"] - 0.72900390625) < 1e-12))

    # LR validation pilots (seed0, 1024 updates, 32MiB train split) vs prior lr4e-4 seed0.
    lr2 = json.loads((HERE / "arc_pilot_lr2e4_summary.json").read_text(encoding="utf-8"))["summary"]["768"]
    lr8 = json.loads((HERE / "arc_pilot_lr8e4_summary.json").read_text(encoding="utf-8"))["summary"]["768"]
    lr4_row = [r for r in csv.DictReader((PRIORSCALE / "arc_pilot768_s05_runs.csv").open(encoding="utf-8"))
               if int(r["seed"]) == 0][0]
    lr4_vt, lr4_vb = float(lr4_row["raw_val_token_acc"]), float(lr4_row["raw_val_bpc"])
    checks.append(("LR validation sweep: lr8e-4 (.66577/1.49855) > lr4e-4 (.65796/1.56389) > "
                   "lr2e-4 (.63953/1.66886) on validation token+BPC (new full runs still use lr4e-4)",
                   lr8["raw_val_token_acc_mean"] > lr4_vt > lr2["raw_val_token_acc_mean"] and
                   lr8["raw_val_bpc_mean"] < lr4_vb < lr2["raw_val_bpc_mean"] and
                   abs(lr8["raw_val_token_acc_mean"] - 0.665771) < 0.001 and
                   abs(lr4_vt - 0.65796) < 0.001))
    # Larger48MiB-slice width768 3-seed validation pilots (1024 updates).
    p48 = json.loads((HERE / "arc_pilot48_w768_s05_summary.json").read_text(encoding="utf-8"))["summary"]["768"]
    p48runs = list(csv.DictReader((HERE / "arc_pilot48_w768_s05_runs.csv").open(encoding="utf-8")))
    checks.append(("larger48MiB-slice width768 sigma0.5 3-seed validation pilot (1024 updates, "
                   "EMA wins raw3/3 paired token+BPC; val0.65015/1.58845; test raw0.65007/1.58263, "
                   "EMA.99 0.65316/1.57570)",
                   len(p48runs) == 3 and tuple(sorted(int(r["seed"]) for r in p48runs)) == SEEDS and
                   all(int(r["updates"]) == 1024 and int(r["batch"]) == 4096 and
                       int(r["epoch_windows"]) == 4194304 and r["full_epoch"] == "False" and
                       int(r["width"]) == 768 for r in p48runs) and
                   p48["ema_paired_wins_test_tok"] == 3 and p48["ema_paired_wins_test_bpc"] == 3 and
                   abs(p48["raw_val_token_acc_mean"] - 0.650146) < 0.001 and
                   abs(p48["ema099_test_bpc_mean"] - 1.575698) < 0.002))

    # Combined ARC768 n=3 (seed0,1 reused; seed2 new fast backend).
    rows = list(csv.DictReader((HERE / "arc_w768_scale_arc_runs.csv").open(encoding="utf-8")))
    s = json.loads((HERE / "arc_w768_scale_arc_summary.json").read_text(encoding="utf-8"))
    curves = json.loads((HERE / "arc_w768_scale_arc_curves.json").read_text(encoding="utf-8"))
    checks.append(("ARC768 combined rows3 seeds0-2", len(rows) == 3 and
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
                int(r["params"]) != 589824 or int(r["mac_per_prediction"]) != 11206656):
            bad.append((r["seed"], "protocol/accounting"))
        for tg in ("raw", "ema099", "ema0995"):
            for k in ("test_token_acc", "test_bpc", "val_token_acc", "val_bpc"):
                if not np.isfinite(float(r[f"{tg}_{k}"])):
                    bad.append((r["seed"], tg, k))
    checks.append(("ARC768 combined full-epoch protocol/accounting/finite", not bad))
    st = s["summary"]["768"]
    bad = []
    if st["n"] != 3 or not st["full_epoch"] or st["updates"] != UPDATES:
        bad.append("meta")
    for tg in ("raw", "ema099", "ema0995"):
        for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc"):
            vals = [float(r[f"{tg}_{metric}"]) for r in rows]
            if (abs(st[f"{tg}_{metric}_mean"] - float(np.mean(vals))) > 1e-12 or
                    abs(st[f"{tg}_{metric}_median"] - float(np.median(vals))) > 1e-12 or
                    abs(st[f"{tg}_{metric}_std"] - float(np.std(vals, ddof=1))) > 1e-12):
                bad.append((tg, metric))
    checks.append(("ARC768 combined summary matches runs.csv", not bad))
    checks.append(("ARC768 curves3x6 finite", len(curves) == 3 and
                   all(len(c["curve"]) == 6 and
                       all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"])
                       for c in curves)))
    prior_arc_rows = list(csv.DictReader((PRIOR / "arc_w768_arc_runs.csv").open(encoding="utf-8")))
    prior_arc_curves = json.loads((PRIOR / "arc_w768_arc_curves.json").read_text(encoding="utf-8"))
    checks.append(("ARC768 seeds0,1 provenance equals published w768_full rows/curves",
                   [r for r in rows if int(r["seed"]) in (0, 1)] == prior_arc_rows and
                   [c for c in curves if int(c["seed"]) in (0, 1)] == prior_arc_curves))

    # Matched TF w768 n=3 (seed0,1 reused; seed2 new).
    trows = list(csv.DictReader((HERE / "arc_w768_scale_tf_match_runs.csv").open(encoding="utf-8")))
    ts = json.loads((HERE / "arc_w768_scale_tf_match_summary.json").read_text(encoding="utf-8"))
    tcurves = json.loads((HERE / "arc_w768_scale_tf_match_curves.json").read_text(encoding="utf-8"))
    checks.append(("TF w768 combined rows3 seeds0-2", len(trows) == 3 and
                   tuple(sorted(int(r["seed"]) for r in trows)) == SEEDS))
    bad = []
    for r in trows:
        if (r["model"] != "TF_match_H19_w768" or int(r["batch"]) != BATCH or
                int(r["updates"]) != UPDATES or r["full_epoch"] != "True" or
                int(r["epoch_windows"]) != EPOCH_WINDOWS or int(r["params"]) != 588892 or
                int(r["mac_per_prediction"]) != 11227632 or r["bf16"] != "True"):
            bad.append((r["seed"], "protocol/accounting"))
    checks.append(("TF w768 combined full-epoch bf16 protocol/accounting", not bad))
    tst = ts["summary"]["TF_match_H19_w768"]
    bad = []
    for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc", "test_ce"):
        vals = [float(r[metric]) for r in trows]
        if (abs(tst[f"{metric}_mean"] - float(np.mean(vals))) > 1e-12 or
                abs(tst[f"{metric}_median"] - float(np.median(vals))) > 1e-12 or
                abs(tst[f"{metric}_std"] - float(np.std(vals, ddof=1))) > 1e-12):
            bad.append(metric)
    checks.append(("TF w768 combined summary matches runs.csv", not bad))
    checks.append(("TF w768 curves3x6 finite", len(tcurves) == 3 and
                   all(len(c["curve"]) == 6 and
                       all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"])
                       for c in tcurves)))
    prior_tf_rows = list(csv.DictReader((PRIOR / "arc_w768_tf_match_runs.csv").open(encoding="utf-8")))
    checks.append(("TF w768 seeds0,1 provenance equals published w768_full rows",
                   [r for r in trows if int(r["seed"]) in (0, 1)] == prior_tf_rows))

    # Stronger-than-width768 TF (1.5x budget) seed0.
    srows = list(csv.DictReader((HERE / "arc_w768_tf_strong_runs.csv").open(encoding="utf-8")))
    ss = json.loads((HERE / "arc_w768_tf_strong_summary.json").read_text(encoding="utf-8"))
    sr = srows[0]
    stress = ss["summary"]["TF_strong_H19_w768"]
    checks.append(("strong-than-width768 TF 1.5x reference protocol/accounting/summary/curve",
                   len(srows) == 1 and sr["model"] == "TF_strong_H19_w768" and
                   int(sr["batch"]) == BATCH and int(sr["updates"]) == UPDATES and
                   sr["full_epoch"] == "True" and int(sr["epoch_windows"]) == EPOCH_WINDOWS and
                   int(sr["params"]) == 884520 and int(sr["mac_per_prediction"]) == 16853760 and
                   sr["bf16"] == "True" and
                   abs(stress["test_token_acc_mean"] - float(sr["test_token_acc"])) < 1e-12 and
                   abs(stress["test_bpc_mean"] - float(sr["test_bpc"])) < 1e-12 and
                   abs(884520 / 589824 - 1.5) < 0.01 and
                   abs(16853760 / 11206656 - 1.504) < 0.01))

    # Results.
    checks.append(("ARC768 n=3 EMA.99 improves mean token+BPC; BPC paired3/3, token paired2/3 "
                   "(seed1 equal); EMA.995 slightly lower mean token but BPC3/3 lower than .99",
                   st["ema099_test_token_acc_mean"] > st["raw_test_token_acc_mean"] and
                   st["ema099_test_bpc_mean"] < st["raw_test_bpc_mean"] and
                   st["ema_paired_wins_test_tok"] == 2 and
                   st["ema_paired_wins_test_bpc"] == 3 and
                   st["ema0995_test_bpc_mean"] < st["ema099_test_bpc_mean"] and
                   st["ema0995_vs_ema099_test_bpc_wins"] == 3 and
                   st["ema0995_vs_ema099_test_tok_wins"] == 0))
    ap = {int(r["seed"]): r for r in rows}
    tp = {int(r["seed"]): r for r in trows}
    arc_tok = sum(float(ap[k]["ema099_test_token_acc"]) > float(tp[k]["test_token_acc"]) for k in SEEDS)
    arc_bpc = sum(float(ap[k]["ema099_test_bpc"]) < float(tp[k]["test_bpc"]) for k in SEEDS)
    checks.append(("ARC768 n=3 vs matched TF w768 n=3 splits: ARC token wins mean+paired3/3 "
                   "(+0.55pt) but loses BPC mean/paired0/3 (-0.0116); no overall matched win",
                   st["ema099_test_token_acc_mean"] > tst["test_token_acc_mean"] + 0.004 and
                   st["ema099_test_bpc_mean"] > tst["test_bpc_mean"] + 0.008 and
                   arc_tok == 3 and arc_bpc == 0))
    checks.append(("ARC768 raw also wins token mean vs TF but loses mean BPC",
                   st["raw_test_token_acc_mean"] > tst["test_token_acc_mean"] and
                   st["raw_test_bpc_mean"] > tst["test_bpc_mean"]))
    checks.append(("stronger-than-width768 TF 1.5x (.7034/1.2619) beats ARC768 EMA.995 on both "
                   "token and BPC; 1.5x params/MAC",
                   float(sr["test_token_acc"]) > st["ema0995_test_token_acc_mean"] and
                   float(sr["test_bpc"]) < st["ema0995_test_bpc_mean"] - 0.02))
    ps = json.loads((PRIORWIDE / "arc_train64_wide_arc_w384_summary.json").read_text(encoding="utf-8"))["summary"]["384"]
    checks.append(("width768 n3 EMA beats width384 n3 by >1pt/>0.05 BPC at4x budget",
                   st["ema099_test_token_acc_mean"] > ps["ema099_test_token_acc_mean"] + 0.01 and
                   st["ema099_test_bpc_mean"] < ps["ema099_test_bpc_mean"] - 0.05))
    checks.append(("context8 majority0.7267 still above all neural models",
                   all(x < base64["baselines"]["context8_majority"]["test_eval"]["token_acc"]
                       for x in (st["ema099_test_token_acc_mean"],
                                 tst["test_token_acc_mean"], float(sr["test_token_acc"])))))

    spj = json.loads((HERE / "speed_bench_scale.json").read_text(encoding="utf-8"))
    checks.append(("speed rows ARC2, TF4, pairs4",
                   len(spj["arc"]) == 2 and len(spj["transformer"]) == 4 and
                   len(spj["pairs"]) == 4))
    bad = []
    for pair in spj["pairs"]:
        if abs(pair["tf_speedup_vs_arc"] - pair["arc_ms"] / pair["tf_ms"]) > 1e-12:
            bad.append((pair["batch"], pair["tf"]))
    checks.append(("speed ratios recompute exactly", not bad))
    checks.append(("fresh GPU speed: matched/strong TF >1.4x faster than ARC768 both batches",
                   all(p["tf_speedup_vs_arc"] > 1.4 for p in spj["pairs"])))

    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    print("ARC768n3", round(st["raw_test_token_acc_mean"], 4), round(st["raw_test_bpc_mean"], 4),
          round(st["ema099_test_token_acc_mean"], 4), round(st["ema099_test_bpc_mean"], 4),
          round(st["ema0995_test_token_acc_mean"], 4), round(st["ema0995_test_bpc_mean"], 4))
    print("TFw768n3", round(tst["test_token_acc_mean"], 4), round(tst["test_bpc_mean"], 4))
    print("strong768", sr["test_token_acc"], sr["test_bpc"])


if __name__ == "__main__":
    main()
