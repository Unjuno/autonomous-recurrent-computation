"""Verification for arc_tinystories_scale_wide_v1 (width768 pilots + 48MiB n3)."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR48 = HERE.parent / "arc_tinystories_train48_v1"
PRIOR64 = HERE.parent / "arc_tinystories_train64_v1"
PRIORWIDE = HERE.parent / "arc_tinystories_wide_v1"
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
SEEDS = (0, 1, 2)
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
    checks.append(("48MiB-train split metadata/baselines same as train48 study",
                   base["prefix_sha256"] == "3de351018966076ad64a13c14f26cd55b26f7d165f2d2e3f39ccb5691b396649" and
                   base["n_train_windows"] == 50331648 and
                   abs(base["baselines"]["context8_majority"]["test_eval"]["token_acc"] - 0.72900390625) < 1e-12))

    # Width768/512/384 pilots (1024 updates = 4,194,304 windows).
    pilots = {}
    bad = []
    for tag in ("pilot768_s05", "pilot768_s075_s1",
                "pilot512_s05_12pct_s1", "pilot384_s05_12pct_s1"):
        s = json.loads((HERE / f"arc_{tag}_summary.json").read_text(encoding="utf-8"))
        w = str(next(iter(s["summary"].keys())))
        st = s["summary"][w]
        rows = list(csv.DictReader((HERE / f"arc_{tag}_runs.csv").open(encoding="utf-8")))
        pilots[tag] = (st, rows)
        for r in rows:
            if int(r["updates"]) != 1024 or int(r["batch"]) != 4096 or \
               int(r["updates"]) * int(r["batch"]) != 4194304 or r["full_epoch"] != "False":
                bad.append((tag, r["seed"], "protocol"))
            if int(r["width"]) != int(w):
                bad.append((tag, "width"))
            for k in ("raw_val_token_acc", "raw_val_bpc", "raw_test_token_acc",
                      "raw_test_bpc", "ema099_test_token_acc", "ema099_test_bpc"):
                if not np.isfinite(float(r[k])):
                    bad.append((tag, k))
    checks.append(("4 width-scaling pilot tags present with 1024-update protocol/finite rows",
                   len(pilots) == 4 and not bad))
    p768 = pilots["pilot768_s05"][0]
    p768_75 = pilots["pilot768_s075_s1"][0]
    p512 = pilots["pilot512_s05_12pct_s1"][0]
    p384 = pilots["pilot384_s05_12pct_s1"][0]
    r768_s1 = next(r for r in pilots["pilot768_s05"][1] if int(r["seed"]) == 1)
    r768_75_s1 = pilots["pilot768_s075_s1"][1][0]
    checks.append(("width768 sigma0.5 beats sigma0.75 on seed1 val token+BPC; 3 seeds (0,1,2)",
                   len(pilots["pilot768_s05"][1]) == 3 and
                   tuple(sorted(int(r["seed"]) for r in pilots["pilot768_s05"][1])) == SEEDS and
                   float(r768_s1["raw_val_token_acc"]) > float(r768_75_s1["raw_val_token_acc"]) and
                   float(r768_s1["raw_val_bpc"]) < float(r768_75_s1["raw_val_bpc"])))
    checks.append(("at matched 1024-update budget seed1, width768 validation beats width384 and "
                   "width512; width384 beats width512",
                   float(r768_s1["raw_val_token_acc"]) > p384["raw_val_token_acc_mean"] and
                   float(r768_s1["raw_val_bpc"]) < p384["raw_val_bpc_mean"] and
                   float(r768_s1["raw_val_token_acc"]) > p512["raw_val_token_acc_mean"] and
                   float(r768_s1["raw_val_bpc"]) < p512["raw_val_bpc_mean"] and
                   p384["raw_val_token_acc_mean"] > p512["raw_val_token_acc_mean"] and
                   p384["raw_val_bpc_mean"] < p512["raw_val_bpc_mean"] and
                   p768["raw_val_token_acc_mean"] > p384["raw_val_token_acc_mean"] and
                   p768["raw_val_bpc_mean"] < p384["raw_val_bpc_mean"] and
                   p768["params"] == 768 * 768 and p768["mac_per_prediction"] == 19 * 768 * 768))

    # Main ARC48 n=3 (seed0 reused).
    rows = list(csv.DictReader((HERE / "arc_scale48_arc_w384_runs.csv").open(encoding="utf-8")))
    s = json.loads((HERE / "arc_scale48_arc_w384_summary.json").read_text(encoding="utf-8"))
    curves = json.loads((HERE / "arc_scale48_arc_w384_curves.json").read_text(encoding="utf-8"))
    checks.append(("ARC48 combined rows3 seeds0-2", len(rows) == 3 and
                   tuple(sorted(int(r["seed"]) for r in rows)) == SEEDS))
    bad = []
    for r in rows:
        if (int(r["width"]) != 384 or int(r["batch"]) != BATCH or int(r["updates"]) != UPDATES or
                r["full_epoch"] != "True" or int(r["epoch_windows"]) != EPOCH_WINDOWS or
                r["codebook"] != "simplex15" or int(r["out_bits"]) != 15 or
                int(r["prep_steps"]) != 4 or int(r["horizon"]) != 19 or
                abs(float(r["sigma_scale"]) - 0.5) > 1e-12 or
                abs(float(r["sigma2"]) - 0.9375) > 1e-12 or
                abs(float(r["lr_hi"]) - 1e-3) > 1e-12 or abs(float(r["lr_lo"]) - 1e-4) > 1e-12 or
                int(r["params"]) != 147456 or int(r["mac_per_prediction"]) != 2801664):
            bad.append((r["seed"], "protocol/accounting"))
        for tg in ("raw", "ema099", "ema0995"):
            for k in ("test_token_acc", "test_bpc", "val_token_acc", "val_bpc"):
                if not np.isfinite(float(r[f"{tg}_{k}"])):
                    bad.append((r["seed"], tg, k))
    checks.append(("ARC48 combined full-epoch protocol/accounting/finite", not bad))
    st = s["summary"]["384"]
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
    checks.append(("ARC48 combined summary matches runs.csv", not bad))
    checks.append(("ARC48 combined curves3x6 finite", len(curves) == 3 and
                   all(len(c["curve"]) == 6 and
                       all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"])
                       for c in curves)))
    prior_arc0 = list(csv.DictReader((PRIOR48 / "arc_train48_arc_w384_runs.csv").open(encoding="utf-8")))[0]
    prior_arc_curve = json.loads((PRIOR48 / "arc_train48_arc_w384_curves.json").read_text(encoding="utf-8"))[0]
    checks.append(("ARC48 seed0 provenance equals published train48 seed0 row/curve",
                   next(r for r in rows if int(r["seed"]) == 0) == prior_arc0 and
                   next(c for c in curves if int(c["seed"]) == 0) == prior_arc_curve))

    # Main TF w384 n=3 (seed0 reused).
    trows = list(csv.DictReader((HERE / "arc_scale48_tf_w384_runs.csv").open(encoding="utf-8")))
    ts = json.loads((HERE / "arc_scale48_tf_w384_summary.json").read_text(encoding="utf-8"))
    tcurves = json.loads((HERE / "arc_scale48_tf_w384_curves.json").read_text(encoding="utf-8"))
    checks.append(("TF48 combined rows3 seeds and seed0 provenance",
                   len(trows) == 3 and tuple(sorted(int(r["seed"]) for r in trows)) == SEEDS and
                   next(r for r in trows if int(r["seed"]) == 0) ==
                   list(csv.DictReader((PRIOR48 / "arc_train48_tf_w384_runs.csv").open(encoding="utf-8")))[0]))
    bad = []
    for r in trows:
        if (r["model"] != "TF_match_H19_w384" or int(r["batch"]) != BATCH or
                int(r["updates"]) != UPDATES or r["full_epoch"] != "True" or
                int(r["epoch_windows"]) != EPOCH_WINDOWS or int(r["params"]) != 147170 or
                int(r["mac_per_prediction"]) != 2815800 or r["bf16"] != "True"):
            bad.append((r["seed"], "protocol/accounting"))
    checks.append(("TF48 combined full-epoch bf16 protocol/accounting", not bad))
    tst = ts["summary"]["TF_match_H19_w384"]
    bad = []
    for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc", "test_ce"):
        vals = [float(r[metric]) for r in trows]
        if (abs(tst[f"{metric}_mean"] - float(np.mean(vals))) > 1e-12 or
                abs(tst[f"{metric}_median"] - float(np.median(vals))) > 1e-12 or
                abs(tst[f"{metric}_std"] - float(np.std(vals, ddof=1))) > 1e-12):
            bad.append(metric)
    checks.append(("TF48 combined summary matches runs.csv", not bad))
    checks.append(("TF48 combined curves3x6 finite", len(tcurves) == 3 and
                   all(len(c["curve"]) == 6 and
                       all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"])
                       for c in tcurves)))

    # Strong TF48.
    srows = list(csv.DictReader((HERE / "arc_scale48_tf_strong_runs.csv").open(encoding="utf-8")))
    ss = json.loads((HERE / "arc_scale48_tf_strong_summary.json").read_text(encoding="utf-8"))
    stresses = ss["summary"]["TF_strong_H19"]
    sr = srows[0]
    checks.append(("TF strong H19 on48MiB seed0 full-epoch protocol/summary/curve",
                   len(srows) == 1 and sr["model"] == "TF_strong_H19" and
                   int(sr["batch"]) == BATCH and int(sr["updates"]) == UPDATES and
                   sr["full_epoch"] == "True" and int(sr["epoch_windows"]) == EPOCH_WINDOWS and
                   int(sr["params"]) == 195620 and int(sr["mac_per_prediction"]) == 3740720 and
                   sr["bf16"] == "True" and
                   abs(stresses["test_token_acc_mean"] - float(sr["test_token_acc"])) < 1e-12 and
                   abs(stresses["test_bpc_mean"] - float(sr["test_bpc"])) < 1e-12 and
                   len(json.loads((HERE / "arc_scale48_tf_strong_curves.json").read_text(encoding="utf-8"))[0]["curve"]) == 6))

    # Results.
    checks.append(("ARC48 EMA improves raw3/3 paired token+BPC",
                   st["ema_paired_wins_test_tok"] == 3 and
                   st["ema_paired_wins_test_bpc"] == 3 and
                   st["ema099_test_token_acc_mean"] > st["raw_test_token_acc_mean"] and
                   st["ema099_test_bpc_mean"] < st["raw_test_bpc_mean"]))
    ap = {int(r["seed"]): r for r in rows}
    tp = {int(r["seed"]): r for r in trows}
    arc_tok = sum(float(ap[k]["ema099_test_token_acc"]) > float(tp[k]["test_token_acc"]) for k in SEEDS)
    arc_bpc = sum(float(ap[k]["ema099_test_bpc"]) < float(tp[k]["test_bpc"]) for k in SEEDS)
    checks.append(("ARC48 EMA.99 beats matched TF48 n=3 on mean token+BPC and paired token3/3, "
                   "BPC2/3 (mixed paired BPC; mean BPC wins narrowly)",
                   st["ema099_test_token_acc_mean"] > tst["test_token_acc_mean"] + 0.003 and
                   st["ema099_test_bpc_mean"] < tst["test_bpc_mean"] - 0.001 and
                   arc_tok == 3 and arc_bpc == 2))
    checks.append(("ARC48 raw wins token3/3 but loses mean BPC to TF48; EMA needed for mean BPC win",
                   st["raw_test_token_acc_mean"] > tst["test_token_acc_mean"] and
                   st["raw_test_bpc_mean"] > tst["test_bpc_mean"]))
    checks.append(("EMA.995 mean token/BPC slightly better than EMA.99 (paired BPC3/3, token2/3)",
                   st["ema0995_test_token_acc_mean"] > st["ema099_test_token_acc_mean"] and
                   st["ema0995_test_bpc_mean"] < st["ema099_test_bpc_mean"] and
                   st["ema0995_vs_ema099_test_bpc_wins"] == 3 and
                   st["ema0995_vs_ema099_test_tok_wins"] == 2))
    ps32 = json.loads((PRIORWIDE / "arc_train64_wide_arc_w384_summary.json").read_text(encoding="utf-8"))["summary"]["384"]
    pt32 = json.loads((PRIORWIDE / "arc_train64_wide_tf_w384_summary.json").read_text(encoding="utf-8"))["summary"]["TF_match_H19_w384"]
    checks.append(("larger48MiB split vs32MiB n=3: TF improves +0.84pt/-0.0137 BPC, ARC improves "
                   "+0.25pt/-0.0033; ARC matched margin shrinks on both token and BPC",
                   tst["test_token_acc_mean"] > pt32["test_token_acc_mean"] + 0.005 and
                   tst["test_bpc_mean"] < pt32["test_bpc_mean"] - 0.01 and
                   st["ema099_test_token_acc_mean"] > ps32["ema099_test_token_acc_mean"] and
                   st["ema099_test_bpc_mean"] < ps32["ema099_test_bpc_mean"] and
                   (st["ema099_test_token_acc_mean"] - tst["test_token_acc_mean"]) <
                   (ps32["ema099_test_token_acc_mean"] - pt32["test_token_acc_mean"]) and
                   (tst["test_bpc_mean"] - st["ema099_test_bpc_mean"]) <
                   (pt32["test_bpc_mean"] - ps32["ema099_test_bpc_mean"])))
    checks.append(("strong TF48 n1 beats ARC48 EMA on both token and BPC; budget1.33x ARC384",
                   float(sr["test_token_acc"]) > st["ema0995_test_token_acc_mean"] and
                   float(sr["test_bpc"]) < st["ema0995_test_bpc_mean"] and
                   abs(195620 / 147456 - 1.327) < 0.02 and
                   abs(3740720 / 2801664 - 1.335) < 0.02))
    checks.append(("context8 majority0.7290 still above all neural models",
                   all(x < base["baselines"]["context8_majority"]["test_eval"]["token_acc"]
                       for x in (float(sr["test_token_acc"]),
                                 st["ema0995_test_token_acc_mean"], tst["test_token_acc_mean"]))))

    spj = json.loads((HERE / "speed_bench_scale48.json").read_text(encoding="utf-8"))
    checks.append(("speed rows: ARC4, TF6, pairs4",
                   len(spj["arc"]) == 4 and len(spj["transformer"]) == 6 and
                   len(spj["pairs"]) == 4))
    bad = []
    for pair in spj["pairs"]:
        if abs(pair["tf_speedup_vs_arc"] - pair["arc_ms"] / pair["tf_ms"]) > 1e-12:
            bad.append(pair["batch"])
    checks.append(("speed ratios recompute exactly", not bad))
    checks.append(("fresh GPU speed: TF still >1.5x faster than ARC384 in both batches",
                   all(p["tf_speedup_vs_arc"] > 1.5 for p in spj["pairs"])))

    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    print("ARC48n3", round(st["raw_test_token_acc_mean"], 4), round(st["raw_test_bpc_mean"], 4),
          round(st["ema099_test_token_acc_mean"], 4), round(st["ema099_test_bpc_mean"], 4),
          round(st["ema0995_test_token_acc_mean"], 4), round(st["ema0995_test_bpc_mean"], 4))
    print("TF48n3", round(tst["test_token_acc_mean"], 4), round(tst["test_bpc_mean"], 4))
    print("strong48", sr["test_token_acc"], sr["test_bpc"])


if __name__ == "__main__":
    main()
