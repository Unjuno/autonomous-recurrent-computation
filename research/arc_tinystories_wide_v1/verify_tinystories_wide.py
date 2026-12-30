"""Verification for arc_tinystories_wide_v1 (width384/512 multi-seed, sigma tuning)."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = HERE.parent / "arc_tinystories_train64_v1"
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
    eq = json.loads((HERE.parent / "arc_language_scale_v1" /
                     "core_equivalence.json").read_text(encoding="utf-8"))
    checks.append(("verified torch ARC backend equivalence reused (<=1.3e-15)", eq["pass"]))
    base = json.loads((HERE / "data_baselines.json").read_text(encoding="utf-8"))
    checks.append(("same 64MiB train-prefix data metadata/baselines",
                   base["prefix_sha256"] == "3de351018966076ad64a13c14f26cd55b26f7d165f2d2e3f39ccb5691b396649" and
                   base["prefix_bytes"] == 67108864 and base["n_train_windows"] == 33554432 and
                   abs(base["baselines"]["context8_majority"]["test_eval"]["token_acc"] - 0.7266845703125) < 1e-12))

    # Pilot sigma tuning (seed1) and width512 3-seed sigma0.5 pilots.
    pilots = {}
    bad = []
    for fn in sorted(HERE.glob("arc_pilot_*_summary.json")):
        tag = fn.name[4:-len("_summary.json")]
        s = json.loads(fn.read_text(encoding="utf-8"))
        w = str(next(iter(s["summary"].keys())))
        st = s["summary"][w]
        rows = list(csv.DictReader((HERE / f"arc_{tag}_runs.csv").open(encoding="utf-8")))
        pilots[tag] = (st, rows)
        if int(rows[0]["updates"]) * int(rows[0]["batch"]) != 8388608 or rows[0]["full_epoch"] != "False":
            bad.append((tag, "protocol"))
        for r in rows:
            for k in ("raw_val_token_acc", "raw_val_bpc", "raw_test_token_acc",
                      "raw_test_bpc", "ema099_test_token_acc", "ema099_test_bpc"):
                if not np.isfinite(float(r[k])):
                    bad.append((tag, k))
    checks.append(("7 pilot result files (6 sigma-tuning + width512 sigma.5 seed0,2) finite quarter-epoch",
                   len(pilots) == 7 and not bad))
    p384_05 = pilots["pilot_w384_s05_s1"][0]
    p384_075 = pilots["pilot_w384_s075_s1"][0]
    p384_10 = pilots["pilot_w384_s10_s1"][0]
    p512_05 = pilots["pilot_w512_s05_s1"][0]
    p512_075 = pilots["pilot_w512_s075_s1"][0]
    p512_10 = pilots["pilot_w512_s10_s1"][0]
    checks.append(("width384 validation selects sigma0.5 over0.75 and1.0 on both val token+BPC",
                   p384_05["raw_val_token_acc_mean"] > p384_075["raw_val_token_acc_mean"] and
                   p384_05["raw_val_bpc_mean"] < p384_075["raw_val_bpc_mean"] and
                   p384_05["raw_val_token_acc_mean"] > p384_10["raw_val_token_acc_mean"] and
                   p384_05["raw_val_bpc_mean"] < p384_10["raw_val_bpc_mean"]))
    checks.append(("width512 validation selects sigma0.5 over0.75 and1.0 on both val token+BPC",
                   p512_05["raw_val_token_acc_mean"] > p512_075["raw_val_token_acc_mean"] and
                   p512_05["raw_val_bpc_mean"] < p512_075["raw_val_bpc_mean"] and
                   p512_05["raw_val_token_acc_mean"] > p512_10["raw_val_token_acc_mean"] and
                   p512_05["raw_val_bpc_mean"] < p512_10["raw_val_bpc_mean"]))
    w512_rows = pilots["pilot_w512_s05"][1]
    w512_all = [pilots["pilot_w512_s05_s1"][1][0]] + w512_rows
    checks.append(("width512 sigma0.5 has3 pilot seeds (0,1,2), 25%-epoch windows, width512/MAC",
                   sorted(int(r["seed"]) for r in w512_all) == [0, 1, 2] and
                   all(int(r["width"]) == 512 and int(r["mac_per_prediction"]) == 19 * 512 * 512 and
                       int(r["updates"]) * int(r["batch"]) == 8388608 for r in w512_all)))
    w512_val_tok = float(np.mean([float(r["raw_val_token_acc"]) for r in w512_all]))
    w512_val_bpc = float(np.mean([float(r["raw_val_bpc"]) for r in w512_all]))
    checks.append(("width512 3-seed mean validation (~0.6658/1.5092) is worse than width384 sigma0.5 pilot "
                   "(0.6683/1.4999) at1.78x MAC -> not promoted",
                   w512_val_tok < p384_05["raw_val_token_acc_mean"] and
                   w512_val_bpc > p384_05["raw_val_bpc_mean"] and
                   abs(w512_val_tok - 0.665812) < 0.001 and
                   abs(w512_val_bpc - 1.509221) < 0.002))

    # Main ARC384 sigma0.5 3 seeds.
    rows = list(csv.DictReader((HERE / "arc_train64_wide_arc_w384_runs.csv").open(encoding="utf-8")))
    s = json.loads((HERE / "arc_train64_wide_arc_w384_summary.json").read_text(encoding="utf-8"))
    curves = json.loads((HERE / "arc_train64_wide_arc_w384_curves.json").read_text(encoding="utf-8"))
    checks.append(("ARC384 main rows3 seeds", len(rows) == 3 and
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
    checks.append(("ARC384 full-epoch protocol/accounting/finite", not bad))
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
    checks.append(("ARC384 summary matches runs.csv", not bad))
    checks.append(("ARC384 curves 3x6 finite", len(curves) == 3 and
                   all(len(c["curve"]) == 6 and
                       all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"])
                       for c in curves)))

    # Matched TF w384: combined seed0 reused + seeds1,2 new.
    trows = list(csv.DictReader((HERE / "arc_train64_wide_tf_w384_runs.csv").open(encoding="utf-8")))
    tsum = json.loads((HERE / "arc_train64_wide_tf_w384_summary.json").read_text(encoding="utf-8"))
    tcurves = json.loads((HERE / "arc_train64_wide_tf_w384_curves.json").read_text(encoding="utf-8"))
    prior_row = list(csv.DictReader((PRIOR / "arc_train64_tf_w384_runs.csv").open(encoding="utf-8")))[0]
    prior_curve = json.loads((PRIOR / "arc_train64_tf_w384_curves.json").read_text(encoding="utf-8"))[0]
    checks.append(("TF w384 combined rows3 seeds and seed0 provenance equals published prior train64 row/curve",
                   len(trows) == 3 and tuple(sorted(int(r["seed"]) for r in trows)) == SEEDS and
                   next(r for r in trows if int(r["seed"]) == 0) == prior_row and
                   next(c for c in tcurves if int(c["seed"]) == 0) == prior_curve))
    bad = []
    for r in trows:
        if (r["model"] != "TF_match_H19_w384" or int(r["batch"]) != BATCH or
                int(r["updates"]) != UPDATES or r["full_epoch"] != "True" or
                int(r["epoch_windows"]) != EPOCH_WINDOWS or int(r["params"]) != 147170 or
                int(r["mac_per_prediction"]) != 2815800 or r["bf16"] != "True" or
                abs(float(r["lr_hi"]) - 0.012) > 1e-12 or abs(float(r["lr_lo"]) - 0.0012) > 1e-12):
            bad.append((r["seed"], "protocol/accounting"))
    checks.append(("TF w384 full-epoch bf16 protocol/accounting", not bad))
    tst = tsum["summary"]["TF_match_H19_w384"]
    bad = []
    for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc", "test_ce"):
        vals = [float(r[metric]) for r in trows]
        if (abs(tst[f"{metric}_mean"] - float(np.mean(vals))) > 1e-12 or
                abs(tst[f"{metric}_median"] - float(np.median(vals))) > 1e-12 or
                abs(tst[f"{metric}_std"] - float(np.std(vals, ddof=1))) > 1e-12):
            bad.append(metric)
    checks.append(("TF w384 summary matches combined runs.csv", not bad))
    checks.append(("TF w384 curves 3x6 finite", len(tcurves) == 3 and
                   all(len(c["curve"]) == 6 and
                       all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"])
                       for c in tcurves)))
    checks.append(("TF w384 params/MAC match ARC384 within1% (0.998/1.005)",
                   abs(147170 / 147456 - 1) < 0.01 and
                   abs(2815800 / 2801664 - 1) < 0.01))

    # Prior strong reference (same data/config family) cross-check.
    strong_rows = list(csv.DictReader((PRIOR / "arc_train64_tf_strong_runs.csv").open(encoding="utf-8")))
    strong = strong_rows[0]
    checks.append(("prior strong H19 reference exists (same train64 data; .6943/1.3096; 195620/3740720)",
                   len(strong_rows) == 1 and int(strong["updates"]) == 8192 and
                   int(strong["params"]) == 195620 and int(strong["mac_per_prediction"]) == 3740720 and
                   abs(float(strong["test_token_acc"]) - 0.6943359375) < 1e-12 and
                   abs(float(strong["test_bpc"]) - 1.30957208496692) < 1e-8))

    # Result checks.
    checks.append(("ARC384 sigma0.5 EMA.99 raw/token improvements and3/3 paired raw wins over raw",
                   st["ema099_test_token_acc_mean"] > st["raw_test_token_acc_mean"] and
                   st["ema099_test_bpc_mean"] < st["raw_test_bpc_mean"] and
                   st["ema_paired_wins_test_tok"] == 3 and
                   st["ema_paired_wins_test_bpc"] == 3))
    checks.append(("EMA.995 slightly beats EMA.99 on mean token+BPC (BPC3/3 paired, token2/3)",
                   st["ema0995_test_token_acc_mean"] > st["ema099_test_token_acc_mean"] and
                   st["ema0995_test_bpc_mean"] < st["ema099_test_bpc_mean"] and
                   st["ema0995_vs_ema099_test_bpc_wins"] == 3 and
                   st["ema0995_vs_ema099_test_tok_wins"] == 2))
    ap = {int(r["seed"]): r for r in rows}
    tp = {int(r["seed"]): r for r in trows}
    arc_tok_wins = sum(float(ap[s]["ema099_test_token_acc"]) > float(tp[s]["test_token_acc"]) for s in SEEDS)
    arc_bpc_wins = sum(float(ap[s]["ema099_test_bpc"]) < float(tp[s]["test_bpc"]) for s in SEEDS)
    checks.append(("ARC384 EMA.99 beats matched TF w384 on both means and3/3 paired token+BPC",
                   st["ema099_test_token_acc_mean"] > tst["test_token_acc_mean"] + 0.008 and
                   st["ema099_test_bpc_mean"] < tst["test_bpc_mean"] - 0.008 and
                   arc_tok_wins == 3 and arc_bpc_wins == 3))
    checks.append(("ARC384 raw also beats matched TF on mean token+BPC",
                   st["raw_test_token_acc_mean"] > tst["test_token_acc_mean"] and
                   st["raw_test_bpc_mean"] < tst["test_bpc_mean"]))
    checks.append(("ARC384 sigma0.5 EMA improves over prior width256 train64 EMA (0.6721/1.4344) by >1pt/>0.05 BPC",
                   st["ema099_test_token_acc_mean"] > 0.6721 + 0.01 and
                   st["ema099_test_bpc_mean"] < 1.4344 - 0.05))
    checks.append(("strong H19 (n=1) still beats ARC384 EMA on token and BPC; 1.33x ARC384 params/MAC",
                   float(strong["test_token_acc"]) > st["ema099_test_token_acc_mean"] + 0.003 and
                   float(strong["test_bpc"]) < st["ema099_test_bpc_mean"] - 0.03 and
                   abs(195620 / 147456 - 1.326) < 0.02 and
                   abs(3740720 / 2801664 - 1.335) < 0.02))
    checks.append(("context8 majority0.7267 still above all neural models "
                   "(strong0.6943, ARC384 EMA.9950.6895, TF w3840.6766)",
                   all(x < base["baselines"]["context8_majority"]["test_eval"]["token_acc"]
                       for x in (float(strong["test_token_acc"]),
                                 st["ema0995_test_token_acc_mean"], tst["test_token_acc_mean"]))))

    spj = json.loads((HERE / "speed_bench_wide.json").read_text(encoding="utf-8"))
    checks.append(("speed rows: ARC6, TF4, pairs2",
                   len(spj["arc"]) == 6 and len(spj["transformer"]) == 4 and
                   len(spj["pairs"]) == 2))
    bad = []
    for pair in spj["pairs"]:
        if abs(pair["tf_speedup_vs_arc"] - pair["arc_ms"] / pair["tf_ms"]) > 1e-12:
            bad.append(pair["batch"])
    checks.append(("speed ratios recompute exactly", not bad))
    checks.append(("matched TF w384 >4x faster than ARC384 in both batches (no ARC speed advantage)",
                   all(p["tf_speedup_vs_arc"] > 4.0 for p in spj["pairs"])))

    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    print("ARC384", round(st["raw_test_token_acc_mean"], 4), round(st["raw_test_bpc_mean"], 4),
          round(st["ema099_test_token_acc_mean"], 4), round(st["ema099_test_bpc_mean"], 4),
          round(st["ema0995_test_token_acc_mean"], 4), round(st["ema0995_test_bpc_mean"], 4))
    print("TFw384", round(tst["test_token_acc_mean"], 4), round(tst["test_bpc_mean"], 4))
    print("strong", strong["test_token_acc"], strong["test_bpc"])


if __name__ == "__main__":
    main()
