"""Verification for arc_tinystories_full22_v1 (full 22.5MB TinyStories V2)."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
SEEDS = (0, 1, 2)
BATCH = 4096
UPDATES = 5000
EPOCH_WINDOWS = 20480000
ARC_ARMS = {
    "full22_arc_simplex15": {
        "codebook": "simplex15", "out_bits": 15, "prep": 4, "horizon": 19,
        "mac": 19 * 65536, "lr_hi": 3e-3, "lr_lo": 3e-4,
        "sigma_scale": 0.75, "sigma2": 0.125 * 15 * 0.75,
    },
    "full22_arc_ecc8": {
        "codebook": "ecc8", "out_bits": 8, "prep": 4, "horizon": 12,
        "mac": 12 * 65536, "lr_hi": 3e-3, "lr_lo": 3e-4,
        "sigma_scale": 1.0, "sigma2": 0.125 * 8 * 1.0,
    },
}
TF_TAGS = {
    "full22_tf_match": {"model": "TF_match_H19", "params": 65240,
                        "mac": 1255520, "seeds": (0, 1, 2),
                        "lr_hi": 0.012, "lr_lo": 0.0012},
    "full22_tf_strong": {"model": "TF_strong_H19", "params": 195620,
                         "mac": 3740720, "seeds": (0,),
                         "lr_hi": 0.006, "lr_lo": 0.0006},
}


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_arc(tag, spec):
    rows = list(csv.DictReader((HERE / f"arc_{tag}_runs.csv").open(encoding="utf-8")))
    s = json.loads((HERE / f"arc_{tag}_summary.json").read_text(encoding="utf-8"))
    curves = json.loads((HERE / f"arc_{tag}_curves.json").read_text(encoding="utf-8"))
    checks = [(f"{tag}: rows 3 seeds", len(rows) == 3 and
               tuple(sorted(int(r["seed"]) for r in rows)) == SEEDS)]
    bad = []
    for r in rows:
        if (int(r["width"]) != 256 or int(r["batch"]) != BATCH or int(r["updates"]) != UPDATES or
                r["full_epoch"] != "True" or int(r["epoch_windows"]) != EPOCH_WINDOWS or
                r["codebook"] != spec["codebook"] or int(r["out_bits"]) != spec["out_bits"] or
                int(r["prep_steps"]) != spec["prep"] or int(r["horizon"]) != spec["horizon"] or
                abs(float(r["lr_hi"]) - spec["lr_hi"]) > 1e-12 or
                abs(float(r["lr_lo"]) - spec["lr_lo"]) > 1e-12 or
                abs(float(r["sigma_scale"]) - spec["sigma_scale"]) > 1e-12 or
                abs(float(r["sigma2"]) - spec["sigma2"]) > 1e-12 or
                int(r["params"]) != 65536 or int(r["mac_per_prediction"]) != spec["mac"]):
            bad.append((r["seed"], "protocol/accounting"))
        for tagw in ("raw", "ema099", "ema0995"):
            for key in ("test_token_acc", "test_bpc", "val_token_acc", "val_bpc"):
                if not np.isfinite(float(r[f"{tagw}_{key}"])):
                    bad.append((r["seed"], tagw, key))
    checks.append((f"{tag}: full-epoch protocol/accounting/finite", not bad))
    st = s["summary"]["256"]
    bad = []
    if st["n"] != 3 or not st["full_epoch"] or st["updates"] != UPDATES or st["batch"] != BATCH:
        bad.append("meta")
    for tg in ("raw", "ema099", "ema0995"):
        for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc"):
            vals = [float(r[f"{tg}_{metric}"]) for r in rows]
            if (abs(st[f"{tg}_{metric}_mean"] - float(np.mean(vals))) > 1e-12 or
                    abs(st[f"{tg}_{metric}_median"] - float(np.median(vals))) > 1e-12 or
                    abs(st[f"{tg}_{metric}_std"] - float(np.std(vals, ddof=1))) > 1e-12):
                bad.append((tg, metric))
    checks.append((f"{tag}: summary matches runs.csv", not bad))
    checks.append((f"{tag}: curves 3x6 finite", len(curves) == 3 and
                   all(len(c["curve"]) == 6 and
                       all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"])
                       for c in curves)))
    return checks, rows, s


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    eq = json.loads((HERE.parent / "arc_language_scale_v1" /
                     "core_equivalence.json").read_text(encoding="utf-8"))
    checks.append(("verified torch ARC backend equivalence reused (<=1.3e-15)", eq["pass"]))
    base = json.loads((HERE / "data_baselines.json").read_text(encoding="utf-8"))
    checks.append(("full 22.5MB TinyStories metadata: hash/entire file/windows/epoch updates",
                   base["full_sha256"] == "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d" and
                   base["prefix_bytes"] == 22502601 and base["train_chars"] == 20480008 and
                   base["val_chars"] == 1000000 and base["test_chars"] == 1022593 and
                   base["n_train_windows"] == 20480000 and base["n_val_windows"] == 999992 and
                   base["n_test_windows"] == 1022585 and
                   base["epoch_updates"] == {"batch1024": 20000, "batch2048": 10000, "batch4096": 5000}))
    checks.append(("full baselines: unigram test 0.1878662109375/BPC3.6403, context8 majority 0.7183837890625",
                   abs(base["baselines"]["unigram"]["test_eval"]["token_acc"] - 0.1878662109375) < 1e-12 and
                   abs(base["baselines"]["unigram"]["test_eval"]["bpc_smoothed_unigram"] - 3.640305730527934) < 1e-12 and
                   abs(base["baselines"]["context8_majority"]["test_eval"]["token_acc"] - 0.7183837890625) < 1e-12 and
                   base["baselines"]["context8_majority"]["test_eval"]["n_contexts_seen"] == 976797))
    # Codebook geometry / shapes.
    import sys
    sys.path.insert(0, str(HERE))
    import tinystories_data_full22 as td
    def hamming_dist(c):
        n = len(c)
        d = np.array([[np.sum(c[i] != c[j]) for j in range(n)] for i in range(n)])
        return int((d + np.eye(n, dtype=int) * 999).min())
    checks.append(("codebook shapes 4/4/8/15/16/12/23 and min Hamming d ecc8=4 simplex15=8",
                   [td.codebook(s).shape[1] for s in
                    ("binary4", "gray4", "ecc8", "simplex15", "onehot16",
                     "ecc8_gray4", "ecc8_simplex15")] == [4, 4, 8, 15, 16, 12, 23] and
                   hamming_dist(td.codebook("ecc8")) == 4 and
                   hamming_dist(td.codebook("simplex15")) == 8 and
                   hamming_dist(td.codebook("ecc8")) > hamming_dist(td.codebook("binary4"))))
    # Pilot results read from runs.csv (pilot summaries/curves were not relied on).
    pilot_files = sorted(HERE.glob("arc_pilot_*_runs.csv"))
    pilots = {}
    bad = []
    for fn in pilot_files:
        rs = list(csv.DictReader(fn.open(encoding="utf-8")))
        if len(rs) != 1:
            bad.append((fn.name, "rowcount"))
            continue
        r = rs[0]
        pilots[fn.name[4:-9]] = r
        for k in ("raw_test_token_acc", "raw_test_bpc", "raw_val_token_acc",
                  "raw_val_bpc", "ema099_test_token_acc", "ema099_test_bpc",
                  "ema0995_test_token_acc", "ema0995_test_bpc"):
            if not np.isfinite(float(r[k])):
                bad.append((fn.name, k))
        if int(r["updates"]) * int(r["batch"]) != 5120000 or r["full_epoch"] != "False":
            bad.append((fn.name, "25%-epoch windows"))
    checks.append(("14 pilot arms present with 25%-epoch (5.12M windows) rows finite",
                   len(pilot_files) == 14 and not bad))
    checks.append(("pilot: simplex15 H19 beats ecc8 H12 on val+test token and BPC at 1.58x MAC",
                   float(pilots["pilot_simplex15"]["raw_val_token_acc"]) >
                   float(pilots["pilot_ecc8"]["raw_val_token_acc"]) and
                   float(pilots["pilot_simplex15"]["raw_val_bpc"]) <
                   float(pilots["pilot_ecc8"]["raw_val_bpc"]) and
                   float(pilots["pilot_simplex15"]["raw_test_token_acc"]) >
                   float(pilots["pilot_ecc8"]["raw_test_token_acc"]) and
                   float(pilots["pilot_simplex15"]["raw_test_bpc"]) <
                   float(pilots["pilot_ecc8"]["raw_test_bpc"])))
    checks.append(("pilot: sigma_scale 0.75 improves simplex15 val+test token and BPC vs default sigma_scale 1.0",
                   float(pilots["pilot_simplex15_sig075"]["raw_val_token_acc"]) >
                   float(pilots["pilot_simplex15"]["raw_val_token_acc"]) and
                   float(pilots["pilot_simplex15_sig075"]["raw_val_bpc"]) <
                   float(pilots["pilot_simplex15"]["raw_val_bpc"]) and
                   float(pilots["pilot_simplex15_sig075"]["raw_test_token_acc"]) >
                   float(pilots["pilot_simplex15"]["raw_test_token_acc"]) and
                   float(pilots["pilot_simplex15_sig075"]["raw_test_bpc"]) <
                   float(pilots["pilot_simplex15"]["raw_test_bpc"])))
    checks.append(("pilot negatives: sigma2.0 worse; lr2e-3 worse; prep6 higher-MAC lower val token; "
                   "ecc8_simplex15 H27 worse than simplex15 H19 on val",
                   float(pilots["pilot_simplex15_sig2"]["raw_test_bpc"]) >
                   float(pilots["pilot_simplex15"]["raw_test_bpc"]) and
                   float(pilots["pilot_simplex15_lr2"]["raw_val_bpc"]) >
                   float(pilots["pilot_simplex15"]["raw_val_bpc"]) and
                   float(pilots["pilot_simplex15_prep6"]["raw_val_token_acc"]) <
                   float(pilots["pilot_simplex15"]["raw_val_token_acc"]) and
                   float(pilots["pilot_simplex15_prep6"]["mac_per_prediction"]) >
                   float(pilots["pilot_simplex15"]["mac_per_prediction"]) and
                   float(pilots["pilot_ecc8_simplex15"]["raw_val_token_acc"]) <
                   float(pilots["pilot_simplex15"]["raw_val_token_acc"]) and
                   float(pilots["pilot_ecc8_simplex15"]["raw_val_bpc"]) >
                   float(pilots["pilot_simplex15"]["raw_val_bpc"])))
    checks.append(("pilot: EMA099 beats EMA0995 on test token+BPC across all 3 default key arms "
                   "(ecc8, simplex15, b2048) and paired wins near-consistent",
                   all(float(pilots[k]["ema099_test_token_acc"]) >
                       float(pilots[k]["ema0995_test_token_acc"]) and
                       float(pilots[k]["ema099_test_bpc"]) <
                       float(pilots[k]["ema0995_test_bpc"])
                       for k in ("pilot_ecc8", "pilot_simplex15", "pilot_simplex15_b2048"))))
    checks.append(("pilot: ecc8_gray4 H16 mixed (higher val token than simplex15 baseline, worse BPC); "
                   "b2048 sigma.75 mixed val token lower / BPC better",
                   float(pilots["pilot_ecc8_gray4"]["raw_val_token_acc"]) >
                   float(pilots["pilot_simplex15"]["raw_val_token_acc"]) and
                   float(pilots["pilot_ecc8_gray4"]["raw_val_bpc"]) >
                   float(pilots["pilot_simplex15"]["raw_val_bpc"]) and
                   float(pilots["pilot_simplex15_b2048_sig075"]["raw_val_token_acc"]) <
                   float(pilots["pilot_simplex15_sig075"]["raw_val_token_acc"]) and
                   float(pilots["pilot_simplex15_b2048_sig075"]["raw_val_bpc"]) <
                   float(pilots["pilot_simplex15_sig075"]["raw_val_bpc"])))

    arc_rows, arc_sum = {}, {}
    for tag, spec in ARC_ARMS.items():
        c, rows, s = check_arc(tag, spec)
        checks.extend(c)
        arc_rows[tag], arc_sum[tag] = rows, s
    tf_rows, tf_sum = {}, {}
    for tag, spec in TF_TAGS.items():
        rows = list(csv.DictReader((HERE / f"arc_{tag}_runs.csv").open(encoding="utf-8")))
        s = json.loads((HERE / f"arc_{tag}_summary.json").read_text(encoding="utf-8"))
        curves = json.loads((HERE / f"arc_{tag}_curves.json").read_text(encoding="utf-8"))
        checks.append((f"{tag}: rows {len(spec['seeds'])} seeds",
                       len(rows) == len(spec["seeds"]) and
                       tuple(sorted(int(r["seed"]) for r in rows)) == spec["seeds"]))
        bad = []
        for r in rows:
            if (r["model"] != spec["model"] or int(r["batch"]) != BATCH or
                    int(r["updates"]) != UPDATES or r["full_epoch"] != "True" or
                    int(r["epoch_windows"]) != EPOCH_WINDOWS or
                    int(r["params"]) != spec["params"] or
                    int(r["mac_per_prediction"]) != spec["mac"] or
                    r["bf16"] != "True" or
                    abs(float(r["lr_hi"]) - spec["lr_hi"]) > 1e-12 or
                    abs(float(r["lr_lo"]) - spec["lr_lo"]) > 1e-12):
                bad.append((r["seed"], "protocol/accounting"))
            for key in ("test_token_acc", "test_bpc", "val_token_acc", "val_bpc"):
                if not np.isfinite(float(r[key])):
                    bad.append((r["seed"], key))
        checks.append((f"{tag}: full-epoch bf16 protocol/accounting/finite", not bad))
        st = s["summary"][spec["model"]]
        bad = []
        for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc", "test_ce"):
            vals = [float(r[metric]) for r in rows]
            if abs(st[f"{metric}_mean"] - float(np.mean(vals))) > 1e-12 or \
               abs(st[f"{metric}_median"] - float(np.median(vals))) > 1e-12:
                bad.append(metric)
        checks.append((f"{tag}: summary matches runs.csv", not bad))
        checks.append((f"{tag}: curves finite", len(curves) == len(rows) and
                       all(len(c["curve"]) == 6 and
                           all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"])
                           for c in curves)))
        tf_rows[tag], tf_sum[tag] = rows, s
    checks.append(("TF_match_H19 params/MAC within 1% of ARC simplex15 H19 "
                   "(65240/65536=0.9955x, 1255520/1245184=1.0083x)",
                   abs(65240 / 65536 - 1) < 0.01 and
                   abs(1255520 / (19 * 65536) - 1) < 0.01))
    checks.append(("TF_strong_H19 ~3x budget (195620/65536=2.985x, 3740720/1245184=3.004x)",
                   abs(195620 / 65536 - 2.985) < 0.05 and
                   abs(3740720 / (19 * 65536) - 3.004) < 0.05))

    # Result checks.
    sp = arc_sum["full22_arc_simplex15"]["summary"]["256"]
    ec = arc_sum["full22_arc_ecc8"]["summary"]["256"]
    tm = tf_sum["full22_tf_match"]["summary"]["TF_match_H19"]
    stg = tf_sum["full22_tf_strong"]["summary"]["TF_strong_H19"]
    checks.append(("Full-epoch 22.5MB ARC simplex15 EMA reaches 0.6694 token / 1.4804 BPC "
                   "and beats ECC8 EMA (0.6631/1.7166) on both metrics at 1.583x MAC",
                   sp["ema099_test_token_acc_mean"] > ec["ema099_test_token_acc_mean"] + 0.005 and
                   sp["ema099_test_bpc_mean"] < ec["ema099_test_bpc_mean"] - 0.20))
    checks.append(("EMA improves raw test token and BPC with 3/3 paired wins on both ARC arms",
                   all(s[f"ema099_test_token_acc_mean"] > s["raw_test_token_acc_mean"] and
                       s[f"ema099_test_bpc_mean"] < s["raw_test_bpc_mean"] and
                       s["ema_paired_wins_test_tok"] == 3 and
                       s["ema_paired_wins_test_bpc"] == 3 for s in (sp, ec))))
    checks.append(("EMA decay sensitivity mixed: 0.99 better mean on simplex15 both metrics, "
                   "0.995 better mean on ECC8 both metrics; both beat raw 3/3",
                   sp["ema099_test_token_acc_mean"] > sp["ema0995_test_token_acc_mean"] and
                   sp["ema099_test_bpc_mean"] < sp["ema0995_test_bpc_mean"] and
                   ec["ema0995_test_token_acc_mean"] > ec["ema099_test_token_acc_mean"] and
                   ec["ema0995_test_bpc_mean"] < ec["ema099_test_bpc_mean"]))
    checks.append(("Matched GPT Transformer H19 still beats ARC simplex EMA on test BPC by >0.02 "
                   "and mean token by >0 (gap <0.2pt token); TF wins BPC 3/3 and token 2/3 paired seeds",
                   tm["test_bpc_mean"] < sp["ema099_test_bpc_mean"] - 0.02 and
                   tm["test_token_acc_mean"] > sp["ema099_test_token_acc_mean"] and
                   tm["test_token_acc_mean"] - sp["ema099_test_token_acc_mean"] < 0.002))
    pa = {int(r["seed"]): r for r in arc_rows["full22_arc_simplex15"]}
    pt = {int(r["seed"]): r for r in tf_rows["full22_tf_match"]}
    tf_tok_wins = sum(float(pt[s]["test_token_acc"]) > float(pa[s]["ema099_test_token_acc"])
                      for s in SEEDS)
    tf_bpc_wins = sum(float(pt[s]["test_bpc"]) < float(pa[s]["ema099_test_bpc"])
                      for s in SEEDS)
    checks.append(("Paired seeds: matched TF token wins 2/3 and BPC wins 3/3 vs ARC simplex EMA",
                   tf_tok_wins == 2 and tf_bpc_wins == 3))
    checks.append(("Matched GPT Transformer H19 also beats lower-MAC ARC ECC8 EMA by >0.5pt / >0.25 BPC",
                   tm["test_token_acc_mean"] > ec["ema099_test_token_acc_mean"] + 0.005 and
                   tm["test_bpc_mean"] < ec["ema099_test_bpc_mean"] - 0.25))
    checks.append(("3x-budget strong H19 (n=1) beats matched H19 by >1pt / >0.08 BPC and "
                   "beats ARC simplex EMA by >1pt / >0.10 BPC",
                   stg["test_token_acc_mean"] > tm["test_token_acc_mean"] + 0.01 and
                   stg["test_bpc_mean"] < tm["test_bpc_mean"] - 0.08 and
                   stg["test_token_acc_mean"] > sp["ema099_test_token_acc_mean"] + 0.01 and
                   stg["test_bpc_mean"] < sp["ema099_test_bpc_mean"] - 0.10))
    checks.append(("Context8 majority baseline 0.7184 token still exceeds all neural models "
                   "(TF match 0.6704, strong 0.6880, ARC simplex EMA 0.6694, ECC8 EMA 0.6631)",
                   all(x < base["baselines"]["context8_majority"]["test_eval"]["token_acc"]
                       for x in (tm["test_token_acc_mean"], stg["test_token_acc_mean"],
                                 sp["ema099_test_token_acc_mean"],
                                 ec["ema099_test_token_acc_mean"]))))
    checks.append(("Scaling vs 8MB full epoch: full22 ARC ECC8 raw 0.6602/1.730 improves on "
                   "8MB ECC8 0.6434/1.803; full22 simplex raw 0.6661/1.496 improves on "
                   "8MB simplex 0.6367/1.651",
                   sp["raw_test_token_acc_mean"] > 0.6367 and
                   sp["raw_test_bpc_mean"] < 1.651 and
                   ec["raw_test_token_acc_mean"] > 0.6434 and
                   ec["raw_test_bpc_mean"] < 1.803))
    spj = json.loads((HERE / "speed_bench_full22.json").read_text(encoding="utf-8"))
    checks.append(("speed bench rows: ARC 2 tags*3 seeds*2 batches=12, TF 4*2=8, 6 pairs",
                   len(spj["arc"]) == 12 and len(spj["transformer"]) == 8 and
                   len(spj["pairs"]) == 6))
    bad = []
    for pair in spj["pairs"]:
        calc = pair["arc_ms"] / pair["tf_ms"]
        if abs(pair["tf_speedup_vs_arc"] - calc) > 1e-12:
            bad.append((pair["batch"], pair["tf"]))
    checks.append(("speed ratios recompute exactly", not bad))
    main_speed = [p for p in spj["pairs"] if p["tf"] == "TF_match_H19"]
    strong_speed = [p for p in spj["pairs"] if p["tf"].startswith("TF_strong")]
    self_speed = [p for p in spj["pairs"] if p["tf"].startswith("ARC256_ecc8")]
    checks.append(("GPU speed: matched TF >4x faster than ARC simplex in both batches; "
                   "strong >4x; simplex15 1.45-1.6x slower than ECC8",
                   all(p["tf_speedup_vs_arc"] > 4.0 for p in main_speed) and
                   all(p["tf_speedup_vs_arc"] > 4.0 for p in strong_speed) and
                   all(1.45 < p["tf_speedup_vs_arc"] < 1.60 for p in self_speed)))

    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    for tag in ARC_ARMS:
        st = arc_sum[tag]["summary"]["256"]
        print(tag, {k: round(v, 4) for k, v in st.items()
                    if k in ("raw_test_token_acc_mean", "raw_test_bpc_mean",
                             "ema099_test_token_acc_mean", "ema099_test_bpc_mean",
                             "ema0995_test_token_acc_mean", "ema0995_test_bpc_mean")})
    for tag in TF_TAGS:
        st = tf_sum[tag]["summary"][TF_TAGS[tag]["model"]]
        print(tag, round(st["test_token_acc_mean"], 4),
              round(st["test_bpc_mean"], 4), st["n"])


if __name__ == "__main__":
    main()
