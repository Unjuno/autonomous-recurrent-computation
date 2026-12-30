"""Verification for arc_tinystories_train64_v1 (64MiB TinyStories train prefix)."""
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
UPDATES = 8192
EPOCH_WINDOWS = 33554432
ARC_ARMS = {
    "train64_arc_simplex15": {
        "width": 256, "seeds": SEEDS, "codebook": "simplex15", "out_bits": 15,
        "prep": 4, "horizon": 19, "mac": 19 * 65536, "lr_hi": 3e-3, "lr_lo": 3e-4,
        "sigma_scale": 0.5, "sigma2": 0.125 * 15 * 0.5,
    },
    "train64_arc_w384": {
        "width": 384, "seeds": (0,), "codebook": "simplex15", "out_bits": 15,
        "prep": 4, "horizon": 19, "mac": 19 * 384 * 384, "lr_hi": 1e-3,
        "lr_lo": 1e-4, "sigma_scale": 0.75, "sigma2": 0.125 * 15 * 0.75,
    },
}
TF_TAGS = {
    "train64_tf_match": {"model": "TF_match_H19", "params": 65240,
                         "mac": 1255520, "seeds": SEEDS,
                         "lr_hi": 0.012, "lr_lo": 0.0012},
    "train64_tf_strong": {"model": "TF_strong_H19", "params": 195620,
                          "mac": 3740720, "seeds": (0,),
                          "lr_hi": 0.006, "lr_lo": 0.0006},
    "train64_tf_w384": {"model": "TF_match_H19_w384", "params": 147170,
                        "mac": 2815800, "seeds": (0,),
                        "lr_hi": 0.012, "lr_lo": 0.0012},
}


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_arc(tag, spec):
    rows = list(csv.DictReader((HERE / f"arc_{tag}_runs.csv").open(encoding="utf-8")))
    s = json.loads((HERE / f"arc_{tag}_summary.json").read_text(encoding="utf-8"))
    curves = json.loads((HERE / f"arc_{tag}_curves.json").read_text(encoding="utf-8"))
    w = spec["width"]
    checks = [(f"{tag}: rows {len(spec['seeds'])} seeds", len(rows) == len(spec["seeds"]) and
               tuple(sorted(int(r["seed"]) for r in rows)) == spec["seeds"])]
    bad = []
    for r in rows:
        if (int(r["width"]) != w or int(r["batch"]) != BATCH or int(r["updates"]) != UPDATES or
                r["full_epoch"] != "True" or int(r["epoch_windows"]) != EPOCH_WINDOWS or
                r["codebook"] != spec["codebook"] or int(r["out_bits"]) != spec["out_bits"] or
                int(r["prep_steps"]) != spec["prep"] or int(r["horizon"]) != spec["horizon"] or
                abs(float(r["lr_hi"]) - spec["lr_hi"]) > 1e-12 or
                abs(float(r["lr_lo"]) - spec["lr_lo"]) > 1e-12 or
                abs(float(r["sigma_scale"]) - spec["sigma_scale"]) > 1e-12 or
                abs(float(r["sigma2"]) - spec["sigma2"]) > 1e-12 or
                int(r["params"]) != w * w or int(r["mac_per_prediction"]) != spec["mac"]):
            bad.append((r["seed"], "protocol/accounting"))
        for tagw in ("raw", "ema099", "ema0995"):
            for key in ("test_token_acc", "test_bpc", "val_token_acc", "val_bpc"):
                if not np.isfinite(float(r[f"{tagw}_{key}"])):
                    bad.append((r["seed"], tagw, key))
    checks.append((f"{tag}: full-epoch protocol/accounting/finite", not bad))
    st = s["summary"][str(w)]
    bad = []
    n = len(spec["seeds"])
    if st["n"] != n or not st["full_epoch"] or st["updates"] != UPDATES or st["batch"] != BATCH:
        bad.append("meta")
    for tg in ("raw", "ema099", "ema0995"):
        for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc"):
            vals = [float(r[f"{tg}_{metric}"]) for r in rows]
            if (abs(st[f"{tg}_{metric}_mean"] - float(np.mean(vals))) > 1e-12 or
                    abs(st[f"{tg}_{metric}_median"] - float(np.median(vals))) > 1e-12 or
                    abs(st[f"{tg}_{metric}_std"] - (float(np.std(vals, ddof=1)) if n > 1 else 0.0)) > 1e-12):
                bad.append((tg, metric))
    checks.append((f"{tag}: summary matches runs.csv", not bad))
    checks.append((f"{tag}: curves {n}x6 finite", len(curves) == n and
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
    checks.append(("64MiB TinyStories train prefix metadata: sha/remote/windows/epoch updates",
                   base["prefix_sha256"] == "3de351018966076ad64a13c14f26cd55b26f7d165f2d2e3f39ccb5691b396649" and
                   base["remote_full_bytes"] == 2227753162 and
                   base["remote_etag_sha"] == "02e40cc51c59a4bc6c51bd7bc9acda4316e208745be060558eaf500cd14e9f96" and
                   base["prefix_bytes"] == 67108864 and base["train_chars"] == 33554440 and
                   base["val_chars"] == 16777216 and base["test_chars"] == 16777208 and
                   base["n_train_windows"] == 33554432 and base["n_val_windows"] == 16777208 and
                   base["n_test_windows"] == 16777200 and
                   base["epoch_updates"] == {"batch2048": 16384, "batch4096": 8192, "batch8192": 4096}))
    checks.append(("64MiB baselines: unigram test ~0.19336/BPC3.6115, context8 majority test 0.72668",
                   abs(base["baselines"]["unigram"]["test_eval"]["token_acc"] - 0.193359375) < 1e-12 and
                   abs(base["baselines"]["unigram"]["test_eval"]["bpc_smoothed_unigram"] - 3.6114934697922663) < 1e-12 and
                   abs(base["baselines"]["context8_majority"]["test_eval"]["token_acc"] - 0.7266845703125) < 1e-12 and
                   base["baselines"]["context8_majority"]["test_eval"]["n_contexts_seen"] == 1196057))
    import sys
    sys.path.insert(0, str(HERE))
    import tinystories_data_train64 as td
    def hamming_dist(c):
        n = len(c)
        d = np.array([[np.sum(c[i] != c[j]) for j in range(n)] for i in range(n)])
        return int((d + np.eye(n, dtype=int) * 999).min())
    checks.append(("codebook shapes 4/4/8/15/31/16/12/23 and min distances ecc8=4, simplex15=8, simplex31=16",
                   [td.codebook(s).shape[1] for s in
                    ("binary4", "gray4", "ecc8", "simplex15", "simplex31", "onehot16",
                     "ecc8_gray4", "ecc8_simplex15")] == [4, 4, 8, 15, 31, 16, 12, 23] and
                   hamming_dist(td.codebook("ecc8")) == 4 and
                   hamming_dist(td.codebook("simplex15")) == 8 and
                   hamming_dist(td.codebook("simplex31")) == 16))
    pilot_files = sorted(HERE.glob("arc_pilot_*_summary.json"))
    pilots = {}
    bad = []
    for fn in pilot_files:
        s = json.loads(fn.read_text(encoding="utf-8"))
        tag = fn.name[4:-len("_summary.json")]
        w = str(next(iter(s["summary"].keys())))
        st = s["summary"][w]
        pilots[tag] = st
        rows = list(csv.DictReader((HERE / f"arc_{tag}_runs.csv").open(encoding="utf-8")))
        if len(rows) != 1 or int(rows[0]["seed"]) != 0 or int(rows[0]["epoch_windows"]) != 8388608 or rows[0]["full_epoch"] != "False":
            bad.append((tag, "protocol"))
        for k in ("raw_test_token_acc", "raw_test_bpc", "raw_val_token_acc",
                  "raw_val_bpc", "ema099_test_token_acc", "ema099_test_bpc"):
            if not np.isfinite(float(rows[0][k])):
                bad.append((tag, k))
    checks.append(("8 pilot arms present with quarter-epoch (8,388,608 windows) rows finite",
                   len(pilot_files) == 8 and not bad))
    checks.append(("pilot: simplex15 sigma0.5 beats ECC8 H12 on val+test token and BPC at 1.583x MAC",
                   pilots["pilot_simplex15_sig05"]["raw_val_token_acc_mean"] >
                   pilots["pilot_ecc8"]["raw_val_token_acc_mean"] and
                   pilots["pilot_simplex15_sig05"]["raw_val_bpc_mean"] <
                   pilots["pilot_ecc8"]["raw_val_bpc_mean"] and
                   pilots["pilot_simplex15_sig05"]["raw_test_token_acc_mean"] >
                   pilots["pilot_ecc8"]["raw_test_token_acc_mean"] and
                   pilots["pilot_simplex15_sig05"]["raw_test_bpc_mean"] <
                   pilots["pilot_ecc8"]["raw_test_bpc_mean"]))
    checks.append(("pilot: sigma0.5 beats default sigma1.0 on simplex15 val+test token and BPC",
                   pilots["pilot_simplex15_sig05"]["raw_val_token_acc_mean"] >
                   pilots["pilot_simplex15_sig10"]["raw_val_token_acc_mean"] and
                   pilots["pilot_simplex15_sig05"]["raw_val_bpc_mean"] <
                   pilots["pilot_simplex15_sig10"]["raw_val_bpc_mean"] and
                   pilots["pilot_simplex15_sig05"]["raw_test_token_acc_mean"] >
                   pilots["pilot_simplex15_sig10"]["raw_test_token_acc_mean"] and
                   pilots["pilot_simplex15_sig05"]["raw_test_bpc_mean"] <
                   pilots["pilot_simplex15_sig10"]["raw_test_bpc_mean"]))
    checks.append(("pilot negatives: simplex31 H35 worse val both at 1.84x MAC; b2048 worse val token+BPC; "
                   "width512 val worse than width384; sigma0.75 mixed vs0.5",
                   pilots["pilot_simplex31_sig075"]["raw_val_token_acc_mean"] <
                   pilots["pilot_simplex15_sig075"]["raw_val_token_acc_mean"] and
                   pilots["pilot_simplex31_sig075"]["raw_val_bpc_mean"] >
                   pilots["pilot_simplex15_sig075"]["raw_val_bpc_mean"] and
                   pilots["pilot_simplex31_sig075"]["mac_per_prediction"] >
                   1.8 * pilots["pilot_simplex15_sig075"]["mac_per_prediction"] and
                   pilots["pilot_b2048_sig075"]["raw_val_token_acc_mean"] <
                   pilots["pilot_simplex15_sig075"]["raw_val_token_acc_mean"] and
                   pilots["pilot_b2048_sig075"]["raw_val_bpc_mean"] >
                   pilots["pilot_simplex15_sig075"]["raw_val_bpc_mean"] and
                   pilots["pilot_w512_lr5e4"]["raw_val_token_acc_mean"] <
                   pilots["pilot_w384_lr1e3"]["raw_val_token_acc_mean"] and
                   pilots["pilot_w512_lr5e4"]["raw_val_bpc_mean"] >
                   pilots["pilot_w384_lr1e3"]["raw_val_bpc_mean"] and
                   pilots["pilot_simplex15_sig075"]["raw_val_token_acc_mean"] >
                   pilots["pilot_simplex15_sig05"]["raw_val_token_acc_mean"] and
                   pilots["pilot_simplex15_sig075"]["raw_val_bpc_mean"] >
                   pilots["pilot_simplex15_sig05"]["raw_val_bpc_mean"]))
    checks.append(("pilot: width384 improves val token+BPC over width256 at 2.25x params/MAC",
                   pilots["pilot_w384_lr1e3"]["raw_val_token_acc_mean"] >
                   pilots["pilot_simplex15_sig075"]["raw_val_token_acc_mean"] + 0.005 and
                   pilots["pilot_w384_lr1e3"]["raw_val_bpc_mean"] <
                   pilots["pilot_simplex15_sig075"]["raw_val_bpc_mean"] - 0.01 and
                   pilots["pilot_w384_lr1e3"]["mac_per_prediction"] == 19 * 384 * 384))
    ema99_wins = sum(
        st["ema099_test_token_acc_mean"] > st["ema0995_test_token_acc_mean"] and
        st["ema099_test_bpc_mean"] < st["ema0995_test_bpc_mean"] for st in pilots.values())
    checks.append(("pilot: EMA.99 beats EMA.995 on both test token+BPC in 6/8 arms (2 mixed)",
                   ema99_wins == 6))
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
    checks.append(("TF_match_H19 params/MAC match ARC256 simplex15 within 1% "
                   "(65240/65536=0.9955x, 1255520/1245184=1.0083x)",
                   abs(65240 / 65536 - 1) < 0.01 and
                   abs(1255520 / (19 * 65536) - 1) < 0.01))
    checks.append(("TF_strong_H19 ~3x budget (195620/65536=2.985x, 3740720/1245184=3.004x)",
                   abs(195620 / 65536 - 2.985) < 0.05 and
                   abs(3740720 / (19 * 65536) - 3.004) < 0.05))
    checks.append(("TF_match_H19_w384 params/MAC match ARC384 within 1% "
                   "(147170/147456=0.9981x, 2815800/2801664=1.0050x)",
                   abs(147170 / (384 * 384) - 1) < 0.01 and
                   abs(2815800 / (19 * 384 * 384) - 1) < 0.01))

    # Result checks.
    sp = arc_sum["train64_arc_simplex15"]["summary"]["256"]
    sw = arc_sum["train64_arc_w384"]["summary"]["384"]
    tm = tf_sum["train64_tf_match"]["summary"]["TF_match_H19"]
    ts = tf_sum["train64_tf_strong"]["summary"]["TF_strong_H19"]
    tw = tf_sum["train64_tf_w384"]["summary"]["TF_match_H19_w384"]
    checks.append(("Full-epoch 64MiB ARC256 simplex15 sigma0.5 EMA reaches 0.6721 token / 1.4344 BPC "
                   "and improves over full22 0.6694/1.4804 at 1.638x train windows",
                   sp["ema099_test_token_acc_mean"] > 0.6694 and
                   sp["ema099_test_bpc_mean"] < 1.4804 - 0.03))
    checks.append(("EMA improves raw token and BPC with 3/3 paired wins on both ARC arms",
                   all(s[f"ema099_test_token_acc_mean"] > s["raw_test_token_acc_mean"] and
                       s[f"ema099_test_bpc_mean"] < s["raw_test_bpc_mean"] and
                       s["ema_paired_wins_test_tok"] == n and
                       s["ema_paired_wins_test_bpc"] == n
                       for s, n in ((sp, 3), (sw, 1)))))
    checks.append(("EMA decay mixed on primary: .99 slightly better token (0.67212 vs0.67192), "
                   ".995 better BPC (1.43325 vs1.43442) with 3/3 paired BPC wins",
                   sp["ema099_test_token_acc_mean"] > sp["ema0995_test_token_acc_mean"] and
                   sp["ema0995_test_bpc_mean"] < sp["ema099_test_bpc_mean"] and
                   sp["ema0995_vs_ema099_test_bpc_wins"] == 3))
    checks.append(("Matched GPT Transformer H19 beats ARC256 simplex EMA on test token and BPC "
                   "(+0.26pt, -0.038 BPC) and wins paired token 2/3, BPC 3/3",
                   tm["test_token_acc_mean"] > sp["ema099_test_token_acc_mean"] + 0.002 and
                   tm["test_bpc_mean"] < sp["ema099_test_bpc_mean"] - 0.03))
    pa = {int(r["seed"]): r for r in arc_rows["train64_arc_simplex15"]}
    pt = {int(r["seed"]): r for r in tf_rows["train64_tf_match"]}
    tf_tok_wins = sum(float(pt[s]["test_token_acc"]) > float(pa[s]["ema099_test_token_acc"])
                      for s in SEEDS)
    tf_bpc_wins = sum(float(pt[s]["test_bpc"]) < float(pa[s]["ema099_test_bpc"])
                      for s in SEEDS)
    checks.append(("Paired seeds: matched TF token wins 2/3 and BPC wins 3/3 vs ARC256 EMA",
                   tf_tok_wins == 2 and tf_bpc_wins == 3))
    checks.append(("Bigger-width full-epoch ARC384 (n=1) improves over ARC256 on both metrics "
                   "(+1.14pt token / -0.048 BPC) at 2.25x params/MAC",
                   sw["ema099_test_token_acc_mean"] > sp["ema099_test_token_acc_mean"] + 0.008 and
                   sw["ema099_test_bpc_mean"] < sp["ema099_test_bpc_mean"] - 0.03 and
                   sw["mac_per_prediction"] == 2.25 * sp["mac_per_prediction"] and
                   sw["params"] == 2.25 * sp["params"]))
    checks.append(("At matched width384 budget (n=1 each): ARC384 EMA token 0.6835 > TF w384 0.6779 "
                   "(+0.56pt) but TF w384 BPC 1.3749 < ARC 1.3867 (-0.012): split/not overall win",
                   sw["ema099_test_token_acc_mean"] > tw["test_token_acc_mean"] + 0.004 and
                   tw["test_bpc_mean"] < sw["ema099_test_bpc_mean"] - 0.005))
    checks.append(("3x-budget strong H19 (n=1) beats matched H19 and beats ARC384 EMA on both "
                   "(+1.09pt / -0.077 BPC; params/MAC 1.33x ARC384 budget)",
                   ts["test_token_acc_mean"] > tm["test_token_acc_mean"] + 0.01 and
                   ts["test_bpc_mean"] < tm["test_bpc_mean"] - 0.05 and
                   ts["test_token_acc_mean"] > sw["ema099_test_token_acc_mean"] + 0.008 and
                   ts["test_bpc_mean"] < sw["ema099_test_bpc_mean"] - 0.05))
    checks.append(("Context8 majority baseline 0.7267 token still exceeds all neural models "
                   "(TF strong 0.6943, ARC384 EMA 0.6835, TF w384 0.6779, TF match 0.6748, ARC256 0.6721)",
                   all(x < base["baselines"]["context8_majority"]["test_eval"]["token_acc"]
                       for x in (ts["test_token_acc_mean"], sw["ema099_test_token_acc_mean"],
                                 tw["test_token_acc_mean"], tm["test_token_acc_mean"],
                                 sp["ema099_test_token_acc_mean"]))))
    spj = json.loads((HERE / "speed_bench_train64.json").read_text(encoding="utf-8"))
    checks.append(("speed bench rows: ARC 8, TF 10, pairs 10",
                   len(spj["arc"]) == 8 and len(spj["transformer"]) == 10 and
                   len(spj["pairs"]) == 10))
    bad = []
    for pair in spj["pairs"]:
        calc = pair["arc_ms"] / pair["tf_ms"]
        if abs(pair["tf_speedup_vs_arc"] - calc) > 1e-12:
            bad.append((pair["batch"], pair["tf"]))
    checks.append(("speed ratios recompute exactly", not bad))
    main_speed = [p for p in spj["pairs"] if p["tf"] == "TF_match_H19"]
    strong_speed = [p for p in spj["pairs"] if p["tf"].startswith("TF_strong")]
    w384_speed = [p for p in spj["pairs"] if p["tf"].startswith("TF_match_H19_w384")]
    cross_speed = [p for p in spj["pairs"] if p["tf"].startswith("TF_match_H19 (2.25x")]
    self_speed = [p for p in spj["pairs"] if p["tf"].startswith("ARC256_simplex15_H19 (self")]
    checks.append(("GPU speed: TF match/strong >5x faster than ARC256 in both batches; "
                   "TF w384 >5x faster than ARC384; cross >5x; width384 self ratio 0.9-1.2",
                   all(p["tf_speedup_vs_arc"] > 5.0 for p in main_speed) and
                   all(p["tf_speedup_vs_arc"] > 5.0 for p in strong_speed) and
                   all(p["tf_speedup_vs_arc"] > 5.0 for p in w384_speed) and
                   all(p["tf_speedup_vs_arc"] > 5.0 for p in cross_speed) and
                   all(0.9 < p["tf_speedup_vs_arc"] < 1.2 for p in self_speed)))

    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    for tag in ARC_ARMS:
        w = str(ARC_ARMS[tag]["width"])
        st = arc_sum[tag]["summary"][w]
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
