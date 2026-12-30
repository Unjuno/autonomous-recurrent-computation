"""Verification for arc_tinystories_multiepoch_v1."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent / "arc_tinystories_w768_lr8_v1"
PRIORSCALE = HERE.parent / "arc_tinystories_w768_scale_v1"
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
BATCH = 4096
EP1 = 33554432
EP2 = 67108864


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
                   base["n_train_windows"] == EP1 and
                   abs(base["baselines"]["context8_majority"]["test_eval"]["token_acc"] - 0.7266845703125) < 1e-12))

    # Validation-only pilots.
    brow = [r for r in csv.DictReader((PRIORSCALE / "arc_pilot_lr8e4_runs.csv").open(encoding="utf-8"))
            if int(r["seed"]) == 0][0]
    bvt, bvb = float(brow["raw_val_token_acc"]), float(brow["raw_val_bpc"])
    btt, btb = float(brow["raw_test_token_acc"]), float(brow["raw_test_bpc"])
    bat, bab = float(brow["ema099_test_token_acc"]), float(brow["ema099_test_bpc"])
    pilots = {}
    bad = []
    specs = {
        "pilot_code31": {"w": 768, "code": "simplex31", "out": 31, "h": 35},
        "pilot_code_combo": {"w": 768, "code": "ecc8_simplex15", "out": 23, "h": 27},
        "pilot_wd0": {"w": 768, "code": "simplex15", "out": 15, "h": 19},
        "pilot_w1024_lr6e4": {"w": 1024, "code": "simplex15", "out": 15, "h": 19},
    }
    for tag, sp in specs.items():
        rows = list(csv.DictReader((HERE / f"arc_{tag}_runs.csv").open(encoding="utf-8")))
        s = json.loads((HERE / f"arc_{tag}_summary.json").read_text(encoding="utf-8"))
        st = s["summary"][str(sp["w"])]
        curves = json.loads((HERE / f"arc_{tag}_curves.json").read_text(encoding="utf-8"))
        pilots[tag] = (st, rows)
        r = rows[0] if len(rows) == 1 else None
        if r is None or int(r["seed"]) != 0 or int(r["width"]) != sp["w"] or int(r["updates"]) != 1024 or \
           int(r["epoch_windows"]) != 4194304 or r["full_epoch"] != "False" or r["epochs"] != "1" or \
           r["codebook"] != sp["code"] or int(r["out_bits"]) != sp["out"] or int(r["horizon"]) != sp["h"] or \
           int(r["mac_per_prediction"]) != sp["h"] * sp["w"] * sp["w"]:
            bad.append((tag, "protocol"))
        if len(curves) != 1 or len(curves[0]["curve"]) != 6:
            bad.append((tag, "curve"))
    checks.append(("4 validation pilots protocol/summary/curve finite", len(pilots) == 4 and not bad))
    c31 = pilots["pilot_code31"][0]
    ccb = pilots["pilot_code_combo"][0]
    wd0 = pilots["pilot_wd0"][0]
    w1024 = pilots["pilot_w1024_lr6e4"][0]
    checks.append(("simplex31 H35: val token lower/BPC better, test token lower/BPC worse -> mixed negative",
                   c31["raw_val_token_acc_mean"] < bvt and
                   c31["raw_val_bpc_mean"] < bvb and
                   c31["raw_test_token_acc_mean"] < btt and
                   c31["raw_test_bpc_mean"] > btb))
    checks.append(("ecc8_simplex15 H27: val token lower, test token+BPC worse -> negative",
                   ccb["raw_val_token_acc_mean"] < bvt and
                   ccb["raw_test_token_acc_mean"] < btt and
                   ccb["raw_test_bpc_mean"] > btb))
    checks.append(("wd0 learning rule: validation token+BPC improve, test token higher but test BPC/EMA BPC "
                   "slightly worse -> validation-positive/mixed, not promoted",
                   wd0["raw_val_token_acc_mean"] > bvt and
                   wd0["raw_val_bpc_mean"] < bvb and
                   wd0["raw_test_token_acc_mean"] > btt and
                   wd0["raw_test_bpc_mean"] > btb and
                   wd0["ema099_test_bpc_mean"] > bab))
    checks.append(("width1024 lr6e-4 pilot improves val+test token+BPC and EMA both over width768 baseline "
                   "-> positive width-scaling candidate, not full-epoched",
                   w1024["raw_val_token_acc_mean"] > bvt and
                   w1024["raw_val_bpc_mean"] < bvb and
                   w1024["raw_test_token_acc_mean"] > btt and
                   w1024["raw_test_bpc_mean"] < btb and
                   w1024["ema099_test_token_acc_mean"] > bat and
                   w1024["ema099_test_bpc_mean"] < bab and
                   w1024["params"] == 1024 * 1024))

    # 2-epoch ARC.
    rows = list(csv.DictReader((HERE / "arc_multi2_arc_runs.csv").open(encoding="utf-8")))
    s = json.loads((HERE / "arc_multi2_arc_summary.json").read_text(encoding="utf-8"))
    curves = json.loads((HERE / "arc_multi2_arc_curves.json").read_text(encoding="utf-8"))
    st = s["summary"]["768"]
    r = rows[0]
    checks.append(("ARC768 2-epoch row protocol/accounting",
                   len(rows) == 1 and int(r["seed"]) == 0 and int(r["width"]) == 768 and
                   int(r["batch"]) == BATCH and int(r["updates"]) == 16384 and
                   int(r["epoch_windows"]) == EP2 and r["epochs"] == "2" and
                   r["full_epoch"] == "False" and r["codebook"] == "simplex15" and
                   int(r["out_bits"]) == 15 and int(r["prep_steps"]) == 4 and int(r["horizon"]) == 19 and
                   abs(float(r["sigma_scale"]) - 0.5) < 1e-12 and
                   abs(float(r["lr_hi"]) - 8e-4) < 1e-12 and
                   int(r["params"]) == 589824 and int(r["mac_per_prediction"]) == 11206656 and
                   len(curves) == 1 and len(curves[0]["curve"]) == 6))
    checks.append(("ARC768 2-epoch summary matches runs.csv",
                   st["n"] == 1 and st["epochs"] == 2 and st["updates"] == 16384 and
                   abs(st["raw_test_token_acc_mean"] - float(r["raw_test_token_acc"])) < 1e-12 and
                   abs(st["ema0995_test_bpc_mean"] - float(r["ema0995_test_bpc"])) < 1e-12))

    # TF 2-epoch matched and strong.
    trows = list(csv.DictReader((HERE / "arc_multi2_tf_match_runs.csv").open(encoding="utf-8")))
    ts = json.loads((HERE / "arc_multi2_tf_match_summary.json").read_text(encoding="utf-8"))
    tcurves = json.loads((HERE / "arc_multi2_tf_match_curves.json").read_text(encoding="utf-8"))
    tst = ts["summary"]["TF_match_H19_w768"]
    tr = trows[0]
    checks.append(("TF match w768 2-epoch seed0 protocol/summary/curve",
                   len(trows) == 1 and tr["model"] == "TF_match_H19_w768" and
                   int(tr["updates"]) == 16384 and int(tr["epoch_windows"]) == EP2 and
                   tr["epochs"] == "2" and tr["full_epoch"] == "False" and
                   int(tr["params"]) == 588892 and int(tr["mac_per_prediction"]) == 11227632 and
                   tr["bf16"] == "True" and
                   abs(tst["test_token_acc_mean"] - float(tr["test_token_acc"])) < 1e-12 and
                   len(tcurves) == 1 and len(tcurves[0]["curve"]) == 6))
    srows = list(csv.DictReader((HERE / "arc_multi2_tf_strong_runs.csv").open(encoding="utf-8")))
    ss = json.loads((HERE / "arc_multi2_tf_strong_summary.json").read_text(encoding="utf-8"))
    sr = srows[0]
    stress = ss["summary"]["TF_strong_H19_w768"]
    checks.append(("TF strong1.5x w768 2-epoch seed0 protocol/summary/curve",
                   len(srows) == 1 and sr["model"] == "TF_strong_H19_w768" and
                   int(sr["updates"]) == 16384 and int(sr["epoch_windows"]) == EP2 and
                   sr["epochs"] == "2" and int(sr["params"]) == 884520 and
                   int(sr["mac_per_prediction"]) == 16853760 and sr["bf16"] == "True" and
                   abs(stress["test_token_acc_mean"] - float(sr["test_token_acc"])) < 1e-12 and
                   len(json.loads((HERE / "arc_multi2_tf_strong_curves.json").read_text(encoding="utf-8"))[0]["curve"]) == 6))

    # Results.
    base_row = [r for r in csv.DictReader((BASE / "arc_w768_lr8_arc_runs.csv").open(encoding="utf-8"))
                if int(r["seed"]) == 0][0]
    checks.append(("2-epoch improves ARC raw token+BPC vs 1-epoch seed0; EMA.995 same token, BPC -0.0307",
                   st["raw_test_token_acc_mean"] > float(base_row["raw_test_token_acc"]) + 0.003 and
                   st["raw_test_bpc_mean"] < float(base_row["raw_test_bpc"]) - 0.02 and
                   abs(st["ema0995_test_token_acc_mean"] - float(base_row["ema0995_test_token_acc"])) < 0.001 and
                   st["ema0995_test_bpc_mean"] < float(base_row["ema0995_test_bpc"]) - 0.02))
    checks.append(("2-epoch ARC raw beats matched TF token but loses BPC; EMA.995 token essentially tied "
                   "(+0.012pt) and loses BPC +0.0055 -> no overall ARC win",
                   st["raw_test_token_acc_mean"] > tst["test_token_acc_mean"] and
                   st["raw_test_bpc_mean"] > tst["test_bpc_mean"] and
                   st["ema0995_test_token_acc_mean"] > tst["test_token_acc_mean"] and
                   st["ema0995_test_token_acc_mean"] - tst["test_token_acc_mean"] < 0.001 and
                   st["ema0995_test_bpc_mean"] > tst["test_bpc_mean"] + 0.003))
    checks.append(("2-epoch strong1.5x TF beats ARC2epoch on both token and BPC",
                   float(sr["test_token_acc"]) > st["raw_test_token_acc_mean"] and
                   float(sr["test_token_acc"]) > st["ema0995_test_token_acc_mean"] and
                   float(sr["test_bpc"]) < st["ema0995_test_bpc_mean"] - 0.02))
    t1 = list(csv.DictReader((PRIORSCALE / "arc_w768_scale_tf_match_runs.csv").open(encoding="utf-8")))[0]
    checks.append(("multi-epoch scaling benefits TF more: TF seed0 +0.99pt/-0.0369 BPC vs ARC raw +0.54pt/-0.0287",
                   float(tr["test_token_acc"]) > float(t1["test_token_acc"]) + 0.008 and
                   float(tr["test_bpc"]) < float(t1["test_bpc"]) - 0.03 and
                   st["raw_test_token_acc_mean"] - float(base_row["raw_test_token_acc"]) <
                   float(tr["test_token_acc"]) - float(t1["test_token_acc"])))

    spj = json.loads((HERE / "speed_bench_multi2.json").read_text(encoding="utf-8"))
    checks.append(("speed rows ARC2, TF4, pairs4",
                   len(spj["arc"]) == 2 and len(spj["transformer"]) == 4 and
                   len(spj["pairs"]) == 4))
    bad = []
    for pair in spj["pairs"]:
        if abs(pair["tf_speedup_vs_arc"] - pair["arc_ms"] / pair["tf_ms"]) > 1e-12:
            bad.append((pair["batch"], pair["tf"]))
    checks.append(("speed ratios recompute exactly", not bad))
    checks.append(("2-epoch trained-weight GPU speed: TF match/strong faster than ARC both batches",
                   all(p["tf_speedup_vs_arc"] > 1.3 for p in spj["pairs"])))

    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    print("ARC2ep", round(st["raw_test_token_acc_mean"], 4), round(st["raw_test_bpc_mean"], 4),
          round(st["ema099_test_token_acc_mean"], 4), round(st["ema099_test_bpc_mean"], 4),
          round(st["ema0995_test_token_acc_mean"], 4), round(st["ema0995_test_bpc_mean"], 4))
    print("TFmatch2ep", round(tst["test_token_acc_mean"], 4), round(tst["test_bpc_mean"], 4))
    print("TFstrong2ep", sr["test_token_acc"], sr["test_bpc"])


if __name__ == "__main__":
    main()
