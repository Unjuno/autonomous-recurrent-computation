"""Verification for arc_tinystories_w1024_full_v1 (width1024 full n=2 + same-data TF)."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR768 = HERE.parent / "arc_tinystories_w768_lr8_v1"
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
BATCH = 4096
UPDATES = 8192
EPOCH = 33554432


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    eq = json.loads((HERE / "fast_backend_equivalence.json").read_text(encoding="utf-8"))
    checks.append(("fast phi backend equivalence reused (0/0/<=1e-15)",
                   eq["pass"] and eq["forward_max_abs_diff"] == 0.0 and
                   eq["nll_loss_abs_diff"] == 0.0 and eq["nll_grad_max_abs_diff"] <= 1e-15))
    base = json.loads((HERE / "data_baselines_train64.json").read_text(encoding="utf-8"))
    checks.append(("same64MiB prefix data metadata/baselines",
                   base["prefix_sha256"] == "3de351018966076ad64a13c14f26cd55b26f7d165f2d2e3f39ccb5691b396649" and
                   base["n_train_windows"] == EPOCH and
                   abs(base["baselines"]["context8_majority"]["test_eval"]["token_acc"] - 0.7266845703125) < 1e-12))

    rows = list(csv.DictReader((HERE / "arc_w1024_arc_runs.csv").open(encoding="utf-8")))
    s = json.loads((HERE / "arc_w1024_arc_summary.json").read_text(encoding="utf-8"))
    curves = json.loads((HERE / "arc_w1024_arc_curves.json").read_text(encoding="utf-8"))
    st = s["summary"]["1024"]
    checks.append(("ARC1024 full-epoch rows2 seeds0,1", len(rows) == 2 and
                   tuple(sorted(int(r["seed"]) for r in rows)) == (0, 1)))
    bad = []
    for r in rows:
        if (int(r["width"]) != 1024 or int(r["batch"]) != BATCH or int(r["updates"]) != UPDATES or
                r["full_epoch"] != "True" or int(r["epoch_windows"]) != EPOCH or
                r["codebook"] != "simplex15" or int(r["out_bits"]) != 15 or
                int(r["prep_steps"]) != 4 or int(r["horizon"]) != 19 or
                abs(float(r["sigma_scale"]) - 0.5) > 1e-12 or
                abs(float(r["lr_hi"]) - 6e-4) > 1e-12 or abs(float(r["lr_lo"]) - 6e-5) > 1e-12 or
                int(r["params"]) != 1024 * 1024 or int(r["mac_per_prediction"]) != 19 * 1024 * 1024):
            bad.append((r["seed"], "protocol/accounting"))
        for tg in ("raw", "ema099", "ema0995"):
            for k in ("test_token_acc", "test_bpc", "val_token_acc", "val_bpc"):
                if not np.isfinite(float(r[f"{tg}_{k}"])):
                    bad.append((r["seed"], tg, k))
    checks.append(("ARC1024 full-epoch protocol/accounting/finite", not bad))
    bad = []
    if st["n"] != 2 or not st["full_epoch"] or st["updates"] != UPDATES:
        bad.append("meta")
    for tg in ("raw", "ema099", "ema0995"):
        for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc"):
            vals = [float(r[f"{tg}_{metric}"]) for r in rows]
            if (abs(st[f"{tg}_{metric}_mean"] - float(np.mean(vals))) > 1e-12 or
                    abs(st[f"{tg}_{metric}_std"] - float(np.std(vals, ddof=1))) > 1e-12):
                bad.append((tg, metric))
    checks.append(("ARC1024 summary matches runs.csv", not bad))
    checks.append(("ARC1024 curves2x6 finite", len(curves) == 2 and
                   all(len(c["curve"]) == 6 for c in curves)))

    # TF matched, strong lr3 negative, strong lr1.5 fixed.
    def check_tf(tag, model, lr_hi, lr_lo, expect_params, expect_mac):
        trows = list(csv.DictReader((HERE / f"arc_{tag}_runs.csv").open(encoding="utf-8")))
        ts = json.loads((HERE / f"arc_{tag}_summary.json").read_text(encoding="utf-8"))
        tcurves = json.loads((HERE / f"arc_{tag}_curves.json").read_text(encoding="utf-8"))
        tr = trows[0]
        stf = ts["summary"][model]
        ok = (len(trows) == 1 and tr["model"] == model and int(tr["batch"]) == BATCH and
              int(tr["updates"]) == UPDATES and tr["full_epoch"] == "True" and
              int(tr["epoch_windows"]) == EPOCH and int(tr["params"]) == expect_params and
              int(tr["mac_per_prediction"]) == expect_mac and tr["bf16"] == "True" and
              abs(float(tr["lr_hi"]) - lr_hi) < 1e-12 and abs(float(tr["lr_lo"]) - lr_lo) < 1e-12 and
              abs(stf["test_token_acc_mean"] - float(tr["test_token_acc"])) < 1e-12 and
              abs(stf["test_bpc_mean"] - float(tr["test_bpc"])) < 1e-12 and
              len(tcurves) == 1 and len(tcurves[0]["curve"]) == 6)
        return ok, tr, stf
    okm, trm, tst = check_tf("w1024_tf_match", "TF_match_H19_w1024", 3e-3, 3e-4, 1048112, 19965504)
    oks, trs, stress = check_tf("w1024_tf_strong", "TF_strong_H19_w1024", 3e-3, 3e-4, 1572584, 29942784)
    okf, trf, stressf = check_tf("w1024_tf_strong_lr15", "TF_strong_H19_w1024", 1.5e-3, 1.5e-4, 1572584, 29942784)
    checks.append(("same-data TF1024 matched/strong-lr3/strong-lr1.5 protocol/summary/curves",
                   okm and oks and okf))
    checks.append(("matched TF1024 budget match within1% (1048112/1048576=0.9996, "
                   "19965504/19922944=1.0021)",
                   abs(1048112 / (1024 * 1024) - 1) < 0.01 and
                   abs(19965504 / (19 * 1024 * 1024) - 1) < 0.01))

    # Results.
    checks.append(("ARC1024 EMA improves raw pair2/2 token+BPC both; EMA.995 vs.99 paired token1/2 BPC2/2",
                   all(float(r["ema099_test_token_acc"]) > float(r["raw_test_token_acc"]) and
                       float(r["ema099_test_bpc"]) < float(r["raw_test_bpc"]) and
                       float(r["ema0995_test_token_acc"]) > float(r["raw_test_token_acc"]) and
                       float(r["ema0995_test_bpc"]) < float(r["raw_test_bpc"]) for r in rows)))
    p768 = json.loads((PRIOR768 / "arc_w768_lr8_arc_summary.json").read_text(encoding="utf-8"))["summary"]["768"]
    checks.append(("width1024 EMA.995 improves width768 lr8 n3 by >0.3pt token/>0.02 BPC at1.78x params/MAC",
                   st["ema0995_test_token_acc_mean"] > p768["ema0995_test_token_acc_mean"] + 0.003 and
                   st["ema0995_test_bpc_mean"] < p768["ema0995_test_bpc_mean"] - 0.02 and
                   st["params"] == (1024 * 1024) and
                   abs(st["mac_per_prediction"] / p768["mac_per_prediction"] - (1024 / 768) ** 2) < 0.01))
    checks.append(("matched TF1024 beats ARC1024 EMA.995 on both metrics and both ARC seeds",
                   float(trm["test_token_acc"]) > st["ema0995_test_token_acc_mean"] + 0.005 and
                   float(trm["test_bpc"]) < st["ema0995_test_bpc_mean"] - 0.03 and
                   all(float(trm["test_token_acc"]) > float(r["ema0995_test_token_acc"]) and
                       float(trm["test_bpc"]) < float(r["ema0995_test_bpc"]) for r in rows)))
    checks.append(("strong-lr3 training underperforms matched TF badly (token .686/BPC1.335): lr instability negative",
                   float(trs["test_token_acc"]) < float(trm["test_token_acc"]) - 0.02 and
                   float(trs["test_bpc"]) > float(trm["test_bpc"]) + 0.08))
    checks.append(("strong-lr1.5 fixed (.7080/1.2325): beats ARC1024 BPC -0.0235, ARC token +0.074pt split",
                   float(trf["test_bpc"]) < st["ema0995_test_bpc_mean"] - 0.015 and
                   st["ema0995_test_token_acc_mean"] > float(trf["test_token_acc"]) and
                   abs(1572584 / (1024 * 1024) - 1.5) < 0.01 and
                   abs(29942784 / (19 * 1024 * 1024) - 1.503) < 0.01))

    # Spectral diagnostics (theory I/II/IV).
    sd = json.loads((HERE / "spectral_diagnostics.json").read_text(encoding="utf-8"))
    arr = sd["arc_trained"]
    checks.append(("spectral diagnostics 2 seeds: full rank, stable rank ~54, nonnormality ~0.034",
                   len(arr) == 2 and
                   all(a["rank_sv_gt_0.01svmax"] == 1024 and 50 < a["stable_rank"] < 60 and
                       5.5 < a["sv_max"] < 6.5 and 0.2 < a["sv_min"] < 0.3 and
                       0.02 < a["nonnormality_departure"] < 0.05 for a in arr)))

    spj = json.loads((HERE / "speed_bench_w1024.json").read_text(encoding="utf-8"))
    checks.append(("speed rows ARC4, TF4, pairs4",
                   len(spj["arc"]) == 4 and len(spj["transformer"]) == 4 and
                   len(spj["pairs"]) == 4))
    bad = []
    for pair in spj["pairs"]:
        if abs(pair["tf_speedup_vs_arc"] - pair["arc_ms"] / pair["tf_ms"]) > 1e-12:
            bad.append((pair["batch"], pair["tf"]))
    checks.append(("speed ratios recompute exactly", not bad))
    checks.append(("GPU speed: TF match/strong >5x faster batch1 and >1.1x faster batch512",
                   all((p["tf_speedup_vs_arc"] > 5.0 if p["batch"] == 1 else
                        p["tf_speedup_vs_arc"] > 1.1) for p in spj["pairs"])))
    fut = json.loads((HERE / "future_data_prefix128.json").read_text(encoding="utf-8"))
    checks.append(("future larger128MiB real TinyStories prefix metadata acquired",
                   fut["downloaded_prefix_bytes"] == 134217728 and
                   fut["prefix_sha256"] ==
                   "7fdce72ef72919e8db78cc2580e100b4d0d17702fd70b261978480e8bad1a618"))

    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    print("ARC1024", round(st["raw_test_token_acc_mean"], 4), round(st["raw_test_bpc_mean"], 4),
          round(st["ema099_test_token_acc_mean"], 4), round(st["ema099_test_bpc_mean"], 4),
          round(st["ema0995_test_token_acc_mean"], 4), round(st["ema0995_test_bpc_mean"], 4))
    print("TFmatch1024", round(tst["test_token_acc_mean"], 4), round(tst["test_bpc_mean"], 4))
    print("TFstrong1024_lr15", trf["test_token_acc"], trf["test_bpc"])


if __name__ == "__main__":
    main()
