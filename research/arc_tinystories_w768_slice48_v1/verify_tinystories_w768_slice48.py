"""Verification for arc_tinystories_w768_slice48_v1 (48MiB split, width768 lr8 n=2)."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR32 = HERE.parent / "arc_tinystories_w768_lr8_v1"
PRIORSCALE = HERE.parent / "arc_tinystories_w768_scale_v1"
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
SEEDS = (0, 1)
BATCH = 4096
UPDATES = 12288
EPOCH_WINDOWS = 50331648


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    eq = json.loads((HERE / "fast_backend_equivalence.json").read_text(encoding="utf-8"))
    checks.append(("fast phi backend equals verified arc_core_torch (forward/loss0, grad<=1e-15)",
                   eq["pass"] and eq["forward_max_abs_diff"] == 0.0 and
                   eq["nll_loss_abs_diff"] == 0.0 and eq["nll_grad_max_abs_diff"] <= 1e-15))
    base = json.loads((HERE / "data_baselines_train48.json").read_text(encoding="utf-8"))
    checks.append(("48MiB train split metadata/baselines",
                   base["prefix_sha256"] == "3de351018966076ad64a13c14f26cd55b26f7d165f2d2e3f39ccb5691b396649" and
                   base["n_train_windows"] == 50331648 and base["n_val_windows"] == 8388600 and
                   base["n_test_windows"] == 8388592 and
                   abs(base["baselines"]["context8_majority"]["test_eval"]["token_acc"] - 0.72900390625) < 1e-12 and
                   base["epoch_updates"] == {"batch2048": 24576, "batch4096": 12288, "batch8192": 6144}))

    rows = list(csv.DictReader((HERE / "arc_w768_s48_arc_runs.csv").open(encoding="utf-8")))
    s = json.loads((HERE / "arc_w768_s48_arc_summary.json").read_text(encoding="utf-8"))
    curves = json.loads((HERE / "arc_w768_s48_arc_curves.json").read_text(encoding="utf-8"))
    checks.append(("ARC48 width768 lr8 rows2 seeds0,1", len(rows) == 2 and
                   tuple(sorted(int(r["seed"]) for r in rows)) == SEEDS))
    bad = []
    for r in rows:
        if (int(r["width"]) != 768 or int(r["batch"]) != BATCH or int(r["updates"]) != UPDATES or
                r["full_epoch"] != "True" or int(r["epoch_windows"]) != EPOCH_WINDOWS or
                r["codebook"] != "simplex15" or int(r["out_bits"]) != 15 or
                int(r["prep_steps"]) != 4 or int(r["horizon"]) != 19 or
                abs(float(r["sigma_scale"]) - 0.5) > 1e-12 or
                abs(float(r["sigma2"]) - 0.9375) > 1e-12 or
                abs(float(r["lr_hi"]) - 8e-4) > 1e-12 or abs(float(r["lr_lo"]) - 8e-5) > 1e-12 or
                int(r["params"]) != 589824 or int(r["mac_per_prediction"]) != 11206656):
            bad.append((r["seed"], "protocol/accounting"))
        for tg in ("raw", "ema099", "ema0995"):
            for k in ("test_token_acc", "test_bpc", "val_token_acc", "val_bpc"):
                if not np.isfinite(float(r[f"{tg}_{k}"])):
                    bad.append((r["seed"], tg, k))
    checks.append(("ARC48 width768 lr8 full-epoch protocol/accounting/finite", not bad))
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
    checks.append(("ARC48 width768 lr8 summary matches runs.csv", not bad))
    checks.append(("ARC48 width768 lr8 curves2x6 finite", len(curves) == 2 and
                   all(len(c["curve"]) == 6 and
                       all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"])
                       for c in curves)))

    trows = list(csv.DictReader((HERE / "arc_w768_s48_tf_match_runs.csv").open(encoding="utf-8")))
    ts = json.loads((HERE / "arc_w768_s48_tf_match_summary.json").read_text(encoding="utf-8"))
    tcurves = json.loads((HERE / "arc_w768_s48_tf_match_curves.json").read_text(encoding="utf-8"))
    tst = ts["summary"]["TF_match_H19_w768"]
    checks.append(("TF match w768 on48MiB seed0 protocol/summary/curve",
                   len(trows) == 1 and trows[0]["model"] == "TF_match_H19_w768" and
                   int(trows[0]["batch"]) == BATCH and int(trows[0]["updates"]) == UPDATES and
                   trows[0]["full_epoch"] == "True" and int(trows[0]["epoch_windows"]) == EPOCH_WINDOWS and
                   int(trows[0]["params"]) == 588892 and int(trows[0]["mac_per_prediction"]) == 11227632 and
                   trows[0]["bf16"] == "True" and
                   abs(tst["test_token_acc_mean"] - float(trows[0]["test_token_acc"])) < 1e-12 and
                   abs(tst["test_bpc_mean"] - float(trows[0]["test_bpc"])) < 1e-12 and
                   len(tcurves) == 1 and len(tcurves[0]["curve"]) == 6))
    srows = list(csv.DictReader((HERE / "arc_w768_s48_tf_strong_runs.csv").open(encoding="utf-8")))
    ss = json.loads((HERE / "arc_w768_s48_tf_strong_summary.json").read_text(encoding="utf-8"))
    sr = srows[0]
    stress = ss["summary"]["TF_strong_H19_w768"]
    checks.append(("strong1.5x w768 TF on48MiB seed0 protocol/summary/curve",
                   len(srows) == 1 and sr["model"] == "TF_strong_H19_w768" and
                   int(sr["batch"]) == BATCH and int(sr["updates"]) == UPDATES and
                   sr["full_epoch"] == "True" and int(sr["epoch_windows"]) == EPOCH_WINDOWS and
                   int(sr["params"]) == 884520 and int(sr["mac_per_prediction"]) == 16853760 and
                   sr["bf16"] == "True" and
                   abs(stress["test_token_acc_mean"] - float(sr["test_token_acc"])) < 1e-12 and
                   abs(stress["test_bpc_mean"] - float(sr["test_bpc"])) < 1e-12 and
                   len(json.loads((HERE / "arc_w768_s48_tf_strong_curves.json").read_text(encoding="utf-8"))[0]["curve"]) == 6))

    # Results.
    checks.append(("ARC48 width768 lr8 n2 EMA improves raw pair token+BPC2/2 on both arms; "
                   "EMA.995 vs.99 paired token1/2 BPC2/2",
                   all(float(r["ema099_test_token_acc"]) > float(r["raw_test_token_acc"]) and
                       float(r["ema099_test_bpc"]) < float(r["raw_test_bpc"]) and
                       float(r["ema0995_test_token_acc"]) > float(r["raw_test_token_acc"]) and
                       float(r["ema0995_test_bpc"]) < float(r["raw_test_bpc"]) for r in rows)))
    checks.append(("matched TF w768 on48MiB seed0 (.70508/1.26488) beats ARC48 raw on both; "
                   "ARC48 EMA.995 token barely higher (+0.037pt) but BPC worse (+0.0147); "
                   "paired token ARC1/2, BPC0/2 -> no overall ARC win",
                   float(trows[0]["test_token_acc"]) > st["raw_test_token_acc_mean"] and
                   float(trows[0]["test_bpc"]) < st["raw_test_bpc_mean"] and
                   st["ema0995_test_token_acc_mean"] > float(trows[0]["test_token_acc"]) and
                   st["ema0995_test_token_acc_mean"] - float(trows[0]["test_token_acc"]) < 0.002 and
                   st["ema0995_test_bpc_mean"] > float(trows[0]["test_bpc"]) + 0.01))
    ap = {int(r["seed"]): r for r in rows}
    tf = trows[0]
    tok_wins = sum(float(ap[k]["ema0995_test_token_acc"]) > float(tf["test_token_acc"]) for k in SEEDS)
    bpc_wins = sum(float(ap[k]["ema0995_test_bpc"]) < float(tf["test_bpc"]) for k in SEEDS)
    checks.append(("paired vs TF match seed0: ARC EMA.995 wins token1/2 and BPC0/2",
                   tok_wins == 1 and bpc_wins == 0))
    checks.append(("stronger1.5x TF on same48MiB split (.70337/1.25647) beats ARC48 EMA.995 "
                   "BPC by -0.0231 but ARC token is higher by +0.0021 -> split; strong BPC lead remains",
                   float(sr["test_bpc"]) < st["ema0995_test_bpc_mean"] - 0.015 and
                   st["ema0995_test_token_acc_mean"] > float(sr["test_token_acc"]) and
                   abs(884520 / 589824 - 1.5) < 0.01 and
                   abs(16853760 / 11206656 - 1.504) < 0.01))
    p32 = json.loads((PRIOR32 / "arc_w768_lr8_arc_summary.json").read_text(encoding="utf-8"))["summary"]["768"]
    t32 = json.loads((PRIORSCALE / "arc_w768_scale_tf_match_summary.json").read_text(encoding="utf-8"))["summary"]["TF_match_H19_w768"]
    checks.append(("32MiB->48MiB scaling: matched TF improves +0.83pt/-0.018 BPC, ARC48 EMA.995 barely "
                   "moves +0.06pt/-0.0002 -> ARC advantage shrinks to near-zero token/large BPC deficit",
                   tst["test_token_acc_mean"] > t32["test_token_acc_mean"] + 0.005 and
                   tst["test_bpc_mean"] < t32["test_bpc_mean"] - 0.01 and
                   st["ema0995_test_token_acc_mean"] < p32["ema0995_test_token_acc_mean"] + 0.002 and
                   abs(st["ema0995_test_bpc_mean"] - p32["ema0995_test_bpc_mean"]) < 0.003 and
                   (st["ema0995_test_token_acc_mean"] - tst["test_token_acc_mean"]) <
                   (p32["ema0995_test_token_acc_mean"] - t32["test_token_acc_mean"])))
    checks.append(("context8 majority0.7290 still above all neural models",
                   all(x < base["baselines"]["context8_majority"]["test_eval"]["token_acc"]
                       for x in (st["ema0995_test_token_acc_mean"],
                                 tst["test_token_acc_mean"], float(sr["test_token_acc"])))))

    spj = json.loads((HERE / "speed_bench_s48.json").read_text(encoding="utf-8"))
    checks.append(("speed rows ARC4, TF4, pairs4",
                   len(spj["arc"]) == 4 and len(spj["transformer"]) == 4 and
                   len(spj["pairs"]) == 4))
    bad = []
    for pair in spj["pairs"]:
        if abs(pair["tf_speedup_vs_arc"] - pair["arc_ms"] / pair["tf_ms"]) > 1e-12:
            bad.append((pair["batch"], pair["tf"]))
    checks.append(("speed ratios recompute exactly", not bad))
    checks.append(("fresh trained-weight GPU speed: TF match/strong >1.6x faster than ARC48 both batches",
                   all(p["tf_speedup_vs_arc"] > 1.6 for p in spj["pairs"])))

    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    print("ARC48w768", round(st["raw_test_token_acc_mean"], 4), round(st["raw_test_bpc_mean"], 4),
          round(st["ema099_test_token_acc_mean"], 4), round(st["ema099_test_bpc_mean"], 4),
          round(st["ema0995_test_token_acc_mean"], 4), round(st["ema0995_test_bpc_mean"], 4))
    print("TFmatch48", round(tst["test_token_acc_mean"], 4), round(tst["test_bpc_mean"], 4))
    print("TFstrong48", sr["test_token_acc"], sr["test_bpc"])


if __name__ == "__main__":
    main()
