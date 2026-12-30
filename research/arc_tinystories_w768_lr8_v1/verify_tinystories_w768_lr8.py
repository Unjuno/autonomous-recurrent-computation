"""Verification for arc_tinystories_w768_lr8_v1 (width768 lr8e-4 3-seed full epoch)."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = HERE.parent / "arc_tinystories_w768_scale_v1"
PRIORFULL = HERE.parent / "arc_tinystories_w768_full_v1"
PRIORSCALE = HERE.parent / "arc_tinystories_scale_wide_v1"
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
    checks.append(("fast phi backend equals verified arc_core_torch (forward/loss diff0, grad<=1e-15)",
                   eq["pass"] and eq["forward_max_abs_diff"] == 0.0 and
                   eq["nll_loss_abs_diff"] == 0.0 and
                   eq["nll_grad_max_abs_diff"] <= 1e-15))
    base64 = json.loads((HERE / "data_baselines_train64.json").read_text(encoding="utf-8"))
    base48 = json.loads((HERE / "data_baselines_train48.json").read_text(encoding="utf-8"))
    checks.append(("same64MiB prefix data metadata for train64/train48 + baselines",
                   base64["prefix_sha256"] == base48["prefix_sha256"] ==
                   "3de351018966076ad64a13c14f26cd55b26f7d165f2d2e3f39ccb5691b396649" and
                   base64["n_train_windows"] == 33554432 and base48["n_train_windows"] == 50331648 and
                   abs(base64["baselines"]["context8_majority"]["test_eval"]["token_acc"] - 0.7266845703125) < 1e-12))

    # Confirm validation LR selection from prior pilot.
    lr8p = json.loads((PRIOR / "arc_pilot_lr8e4_summary.json").read_text(encoding="utf-8"))["summary"]["768"]
    lr2p = json.loads((PRIOR / "arc_pilot_lr2e4_summary.json").read_text(encoding="utf-8"))["summary"]["768"]
    lr4r = [r for r in csv.DictReader((PRIORSCALE / "arc_pilot768_s05_runs.csv").open(encoding="utf-8"))
            if int(r["seed"]) == 0][0]
    checks.append(("validation LR selection prior pilot: lr8e-4 > lr4e-4 > lr2e-4 val token+BPC",
                   lr8p["raw_val_token_acc_mean"] > float(lr4r["raw_val_token_acc"]) > lr2p["raw_val_token_acc_mean"] and
                   lr8p["raw_val_bpc_mean"] < float(lr4r["raw_val_bpc"]) < lr2p["raw_val_bpc_mean"]))

    # Larger48MiB lr8 pilot vs prior lr4 pilot.
    p48 = json.loads((HERE / "arc_pilot48_lr8_summary.json").read_text(encoding="utf-8"))["summary"]["768"]
    p48runs = list(csv.DictReader((HERE / "arc_pilot48_lr8_runs.csv").open(encoding="utf-8")))
    p48_4 = json.loads((PRIOR / "arc_pilot48_w768_s05_summary.json").read_text(encoding="utf-8"))["summary"]["768"]
    checks.append(("larger48MiB width768 lr8 pilot seeds0-2: val .66032/1.51945 beats lr4 pilot "
                   ".65015/1.58845; EMA.99 wins raw3/3 paired both; EMA.99 beats .9950/0 both",
                   len(p48runs) == 3 and tuple(sorted(int(r["seed"]) for r in p48runs)) == SEEDS and
                   all(int(r["updates"]) == 1024 and int(r["batch"]) == 4096 and
                       int(r["epoch_windows"]) == 4194304 and r["full_epoch"] == "False" and
                       int(r["width"]) == 768 and abs(float(r["lr_hi"]) - 8e-4) < 1e-12
                       for r in p48runs) and
                   p48["raw_val_token_acc_mean"] > p48_4["raw_val_token_acc_mean"] + 0.008 and
                   p48["raw_val_bpc_mean"] < p48_4["raw_val_bpc_mean"] - 0.05 and
                   p48["ema_paired_wins_test_tok"] == 3 and p48["ema_paired_wins_test_bpc"] == 3 and
                   p48["ema0995_vs_ema099_test_tok_wins"] == 0 and
                   p48["ema0995_vs_ema099_test_bpc_wins"] == 0 and
                   abs(p48["raw_val_token_acc_mean"] - 0.660319) < 0.001 and
                   abs(p48["raw_val_bpc_mean"] - 1.519454) < 0.002))

    # Main lr8 3 seeds.
    rows = list(csv.DictReader((HERE / "arc_w768_lr8_arc_runs.csv").open(encoding="utf-8")))
    s = json.loads((HERE / "arc_w768_lr8_arc_summary.json").read_text(encoding="utf-8"))
    curves = json.loads((HERE / "arc_w768_lr8_arc_curves.json").read_text(encoding="utf-8"))
    checks.append(("ARC768 lr8 rows3 seeds0-2", len(rows) == 3 and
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
    checks.append(("ARC768 lr8 full-epoch protocol/accounting/finite", not bad))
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
    checks.append(("ARC768 lr8 summary matches runs.csv", not bad))
    checks.append(("ARC768 lr8 curves3x6 finite", len(curves) == 3 and
                   all(len(c["curve"]) == 6 and
                       all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"])
                       for c in curves)))

    # Comparisons against prior lr4, matched TF, strong 1.5x.
    pold = json.loads((PRIOR / "arc_w768_scale_arc_summary.json").read_text(encoding="utf-8"))["summary"]["768"]
    checks.append(("lr8e-4 full improves over lr4e-4 n=3 on EMA.99 and EMA.995 both token+BPC",
                   st["ema099_test_token_acc_mean"] > pold["ema099_test_token_acc_mean"] + 0.001 and
                   st["ema099_test_bpc_mean"] < pold["ema099_test_bpc_mean"] - 0.008 and
                   st["ema0995_test_token_acc_mean"] > pold["ema0995_test_token_acc_mean"] + 0.002 and
                   st["ema0995_test_bpc_mean"] < pold["ema0995_test_bpc_mean"] - 0.008))
    checks.append(("EMA helps raw: .99 token2/3 BPC3/3; .995 token2/3 BPC3/3; "
                   ".995 beats .99 on mean both (paired token2/3 BPC3/3)",
                   st["ema_paired_wins_test_tok"] == 2 and
                   st["ema_paired_wins_test_bpc"] == 3 and
                   st["ema995_paired_wins_test_tok"] == 2 and
                   st["ema995_paired_wins_test_bpc"] == 3 and
                   st["ema0995_test_token_acc_mean"] > st["ema099_test_token_acc_mean"] and
                   st["ema0995_test_bpc_mean"] < st["ema099_test_bpc_mean"] and
                   st["ema0995_vs_ema099_test_tok_wins"] == 2 and
                   st["ema0995_vs_ema099_test_bpc_wins"] == 3))
    tst = json.loads((PRIOR / "arc_w768_scale_tf_match_summary.json").read_text(encoding="utf-8"))["summary"]["TF_match_H19_w768"]
    trows = list(csv.DictReader((PRIOR / "arc_w768_scale_tf_match_runs.csv").open(encoding="utf-8")))
    ap = {int(r["seed"]): r for r in rows}
    tp = {int(r["seed"]): r for r in trows}
    tok99 = sum(float(ap[k]["ema099_test_token_acc"]) > float(tp[k]["test_token_acc"]) for k in SEEDS)
    bpc99 = sum(float(ap[k]["ema099_test_bpc"]) < float(tp[k]["test_bpc"]) for k in SEEDS)
    tok995 = sum(float(ap[k]["ema0995_test_token_acc"]) > float(tp[k]["test_token_acc"]) for k in SEEDS)
    bpc995 = sum(float(ap[k]["ema0995_test_bpc"]) < float(tp[k]["test_bpc"]) for k in SEEDS)
    checks.append(("ARC768 lr8 EMA wins matched TF w768 n=3 on BOTH mean token and mean BPC "
                   "(EMA.99 +0.75pt/-0.0017 BPC; EMA.995 +0.81pt/-0.0030 BPC); "
                   "paired token3/3 both; BPC paired1/3(.99) or2/3(.995) -> mean BPC win narrow/mixed",
                   st["ema099_test_token_acc_mean"] > tst["test_token_acc_mean"] + 0.005 and
                   st["ema099_test_bpc_mean"] < tst["test_bpc_mean"] and
                   st["ema0995_test_token_acc_mean"] > tst["test_token_acc_mean"] + 0.005 and
                   st["ema0995_test_bpc_mean"] < tst["test_bpc_mean"] and
                   tok99 == 3 and bpc99 == 1 and tok995 == 3 and bpc995 == 2))
    checks.append(("ARC768 lr8 raw wins matched TF token but loses mean BPC; EMA needed for BPC mean win",
                   st["raw_test_token_acc_mean"] > tst["test_token_acc_mean"] and
                   st["raw_test_bpc_mean"] > tst["test_bpc_mean"]))
    strong = list(csv.DictReader((PRIOR / "arc_w768_tf_strong_runs.csv").open(encoding="utf-8")))[0]
    checks.append(("vs stronger1.5x TF (.7034/1.2619): ARC lr8 EMA.995 token now wins slightly "
                   "(+0.15pt) but strong BPC still wins clearly (-0.0179) -> split",
                   st["ema0995_test_token_acc_mean"] > float(strong["test_token_acc"]) and
                   st["ema0995_test_bpc_mean"] > float(strong["test_bpc"]) + 0.01))
    checks.append(("context8 majority0.7267 still above all neural models",
                   all(x < base64["baselines"]["context8_majority"]["test_eval"]["token_acc"]
                       for x in (st["ema0995_test_token_acc_mean"],
                                 tst["test_token_acc_mean"], float(strong["test_token_acc"])))))

    spj = json.loads((HERE / "speed_bench_lr8.json").read_text(encoding="utf-8"))
    checks.append(("speed rows ARC6, TF6, pairs2",
                   len(spj["arc"]) == 6 and len(spj["transformer"]) == 6 and
                   len(spj["pairs"]) == 2))
    bad = []
    for pair in spj["pairs"]:
        if abs(pair["tf_speedup_vs_arc"] - pair["arc_ms"] / pair["tf_ms"]) > 1e-12:
            bad.append(pair["batch"])
    checks.append(("speed ratios recompute exactly", not bad))
    checks.append(("matched TF w768 architecture >1.5x faster than ARC lr8 in both batches "
                   "(random-init TF timing; trained weights unavailable)",
                   all(p["tf_speedup_vs_arc"] > 1.5 for p in spj["pairs"])))

    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    print("ARC768lr8", round(st["raw_test_token_acc_mean"], 4), round(st["raw_test_bpc_mean"], 4),
          round(st["ema099_test_token_acc_mean"], 4), round(st["ema099_test_bpc_mean"], 4),
          round(st["ema0995_test_token_acc_mean"], 4), round(st["ema0995_test_bpc_mean"], 4))
    print("TFw768n3", round(tst["test_token_acc_mean"], 4), round(tst["test_bpc_mean"], 4))
    print("strong768", strong["test_token_acc"], strong["test_bpc"])


if __name__ == "__main__":
    main()
