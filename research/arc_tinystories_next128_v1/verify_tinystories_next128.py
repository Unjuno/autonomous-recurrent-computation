"""Verification for arc_tinystories_next128_v1 (fresh next128MiB chunk, 20MiB train)."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
BATCH = 4096
UPDATES = 5120
EPOCH = 20971520
CHUNK_SHA = "3cf5e2afa2738c0ff474b24533a6e2fb8022879ab727d41dd3beba6209897ead"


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
    base = json.loads((HERE / "data_baselines.json").read_text(encoding="utf-8"))
    checks.append(("next128MiB chunk fresh20MiB-split metadata/hash/baselines",
                   base["prefix_sha256"] == CHUNK_SHA and
                   base["prefix_bytes"] == 134217728 and
                   base["chunk_global_offset"] == 134217728 and
                   base["train_offset"] == 0 and base["val_offset"] == 33554432 and
                   base["test_offset"] == 67108864 and base["train_chars"] == 20971528 and
                   base["val_chars"] == 33554432 and base["test_chars"] == 33554432 and
                   base["n_train_windows"] == EPOCH and base["n_val_windows"] == 33554424 and
                   base["n_test_windows"] == 33554424 and
                   base["epoch_updates"] == {"batch2048": 10240, "batch4096": 5120, "batch8192": 2560} and
                   abs(base["baselines"]["unigram"]["test_eval"]["token_acc"] - 0.1898193359375) < 1e-12 and
                   abs(base["baselines"]["unigram"]["test_eval"]["bpc_smoothed_unigram"] - 3.6029144161350115) < 1e-10 and
                   abs(base["baselines"]["context8_majority"]["test_eval"]["token_acc"] - 0.725830078125) < 1e-12 and
                   base["baselines"]["context8_majority"]["test_eval"]["n_contexts_seen"] == 990672 and
                   abs(base["baselines"]["context8_majority"]["test_eval"]["seen_fraction"] - 0.9781494140625) < 1e-12))

    # Strong lr validation sweep.
    lr = {}
    for tag in ("lr15", "lr2", "lr25"):
        s = json.loads((HERE / f"arc_n128_pilot_{tag}_summary.json").read_text(encoding="utf-8"))["summary"]["TF_strong_H19_w1024"]
        lr[tag] = s
    checks.append(("strong1024 lr sweep: lr2 lowest val BPC1.82466 and highest val token0.58728; selected lr2",
                   lr["lr2"]["val_bpc_mean"] < lr["lr15"]["val_bpc_mean"] < lr["lr25"]["val_bpc_mean"] and
                   lr["lr2"]["val_token_acc_mean"] > lr["lr25"]["val_token_acc_mean"] > lr["lr15"]["val_token_acc_mean"] and
                   all(abs(lr[t]["val_bpc_mean"] - v) < 1e-8 for t, v in
                       (("lr15", 1.846919946291362), ("lr2", 1.8246595653574165),
                        ("lr25", 1.8553857277865897)))))

    # ARC arm.
    arc_rows = list(csv.DictReader((HERE / "arc_n128_arc1024_runs.csv").open(encoding="utf-8")))
    arc_sum = json.loads((HERE / "arc_n128_arc1024_summary.json").read_text(encoding="utf-8"))
    arc_curves = json.loads((HERE / "arc_n128_arc1024_curves.json").read_text(encoding="utf-8"))
    ast = arc_sum["summary"]["1024"]
    bad = []
    if len(arc_rows) != 1 or int(arc_rows[0]["seed"]) != 0:
        bad.append("rows")
    r = arc_rows[0]
    if (int(r["width"]) != 1024 or int(r["batch"]) != BATCH or int(r["updates"]) != UPDATES or
            r["full_epoch"] != "True" or int(r["epoch_windows"]) != EPOCH or
            r["codebook"] != "simplex15" or int(r["out_bits"]) != 15 or
            int(r["prep_steps"]) != 4 or int(r["horizon"]) != 19 or
            r["times_zero_based"] != "[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]" or
            abs(float(r["sigma_scale"]) - 0.5) > 1e-12 or
            abs(float(r["lr_hi"]) - 6e-4) > 1e-12 or abs(float(r["lr_lo"]) - 6e-5) > 1e-12 or
            int(r["params"]) != 1024 * 1024 or int(r["mac_per_prediction"]) != 19 * 1024 * 1024):
        bad.append("protocol")
    for tg in ("raw", "ema099", "ema0995"):
        for k in ("test_token_acc", "test_bpc", "val_token_acc", "val_bpc"):
            if not np.isfinite(float(r[f"{tg}_{k}"])):
                bad.append((tg, k))
    if len(arc_curves) != 1 or len(arc_curves[0]["curve"]) != 6:
        bad.append("curve")
    for tg in ("raw", "ema099", "ema0995"):
        for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc"):
            if abs(ast[f"{tg}_{metric}_mean"] - float(r[f"{tg}_{metric}"])) > 1e-12:
                bad.append((tg, metric))
    checks.append(("ARC1024 fresh20MiB full-epoch protocol/accounting/summary/curve", not bad))

    # TF arms.
    tfs = {}
    specs = {
        "n128_match1024": ("TF_match_H19_w1024", 1048112, 19965504, 3e-3, 3e-4),
        "n128_strong1024": ("TF_strong_H19_w1024", 1572584, 29942784, 2e-3, 2e-4),
    }
    bad = []
    for tag, (model, params, mac, lr_hi, lr_lo) in specs.items():
        rows = list(csv.DictReader((HERE / f"arc_{tag}_runs.csv").open(encoding="utf-8")))
        s = json.loads((HERE / f"arc_{tag}_summary.json").read_text(encoding="utf-8"))
        curves = json.loads((HERE / f"arc_{tag}_curves.json").read_text(encoding="utf-8"))
        r = rows[0] if len(rows) == 1 else None
        st = s["summary"][model]
        tfs[tag] = st
        if r is None or r["model"] != model or int(r["batch"]) != BATCH or \
           int(r["updates"]) != UPDATES or r["full_epoch"] != "True" or \
           int(r["epoch_windows"]) != EPOCH or int(r["params"]) != params or \
           int(r["mac_per_prediction"]) != mac or r["bf16"] != "True" or \
           abs(float(r["lr_hi"]) - lr_hi) > 1e-12 or abs(float(r["lr_lo"]) - lr_lo) > 1e-12:
            bad.append((tag, "protocol"))
        if len(curves) != 1 or len(curves[0]["curve"]) != 6:
            bad.append((tag, "curve"))
        if abs(st["test_token_acc_mean"] - float(r["test_token_acc"])) > 1e-12 or \
           abs(st["test_bpc_mean"] - float(r["test_bpc"])) > 1e-12:
            bad.append((tag, "summary"))
    checks.append(("same-data TF match1024/strong1024 lr2 arms protocol/summary/curves",
                   len(tfs) == 2 and not bad))

    # Seed1 full-epoch replication + combined 2-seed aggregation.
    s1_arc_rows = list(csv.DictReader((HERE / "arc_n128_s1_arc1024_runs.csv").open(encoding="utf-8")))
    s1_arc_sum = json.loads((HERE / "arc_n128_s1_arc1024_summary.json").read_text(encoding="utf-8"))
    s1_arc_curves = json.loads((HERE / "arc_n128_s1_arc1024_curves.json").read_text(encoding="utf-8"))
    s1a = s1_arc_sum["summary"]["1024"]
    bad = []
    if len(s1_arc_rows) != 1 or int(s1_arc_rows[0]["seed"]) != 1:
        bad.append("rows")
    r = s1_arc_rows[0]
    if (int(r["width"]) != 1024 or int(r["batch"]) != BATCH or int(r["updates"]) != UPDATES or
            r["full_epoch"] != "True" or int(r["epoch_windows"]) != EPOCH or
            r["codebook"] != "simplex15" or int(r["out_bits"]) != 15 or
            int(r["prep_steps"]) != 4 or int(r["horizon"]) != 19 or
            abs(float(r["sigma_scale"]) - 0.5) > 1e-12 or
            abs(float(r["lr_hi"]) - 6e-4) > 1e-12 or abs(float(r["lr_lo"]) - 6e-5) > 1e-12 or
            int(r["params"]) != 1024 * 1024 or int(r["mac_per_prediction"]) != 19 * 1024 * 1024):
        bad.append("protocol")
    if len(s1_arc_curves) != 1 or len(s1_arc_curves[0]["curve"]) != 6:
        bad.append("curve")
    for tg in ("raw", "ema099", "ema0995"):
        for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc"):
            if abs(s1a[f"{tg}_{metric}_mean"] - float(r[f"{tg}_{metric}"])) > 1e-12:
                bad.append((tg, metric))
    checks.append(("seed1 ARC1024 fresh20MiB full-epoch protocol/accounting/summary/curve", not bad))

    s1_tfs = {}
    bad = []
    for tag, (model, params, mac, lr_hi, lr_lo) in specs.items():
        s1tag = tag.replace("n128_", "n128_s1_")
        rows = list(csv.DictReader((HERE / f"arc_{s1tag}_runs.csv").open(encoding="utf-8")))
        s = json.loads((HERE / f"arc_{s1tag}_summary.json").read_text(encoding="utf-8"))
        curves = json.loads((HERE / f"arc_{s1tag}_curves.json").read_text(encoding="utf-8"))
        r = rows[0] if len(rows) == 1 else None
        st = s["summary"][model]
        s1_tfs[tag] = st
        if r is None or int(r["seed"]) != 1 or r["model"] != model or int(r["batch"]) != BATCH or \
           int(r["updates"]) != UPDATES or r["full_epoch"] != "True" or \
           int(r["epoch_windows"]) != EPOCH or int(r["params"]) != params or \
           int(r["mac_per_prediction"]) != mac or r["bf16"] != "True" or \
           abs(float(r["lr_hi"]) - lr_hi) > 1e-12 or abs(float(r["lr_lo"]) - lr_lo) > 1e-12:
            bad.append((s1tag, "protocol"))
        if len(curves) != 1 or len(curves[0]["curve"]) != 6:
            bad.append((s1tag, "curve"))
        if abs(st["test_token_acc_mean"] - float(r["test_token_acc"])) > 1e-12 or \
           abs(st["test_bpc_mean"] - float(r["test_bpc"])) > 1e-12:
            bad.append((s1tag, "summary"))
    checks.append(("seed1 same-data TF match1024/strong1024 lr2 protocol/summary/curves",
                   len(s1_tfs) == 2 and not bad))
    ms = json.loads((HERE / "next128_multiseed_summary.json").read_text(encoding="utf-8"))
    checks.append(("multi-seed n=2 aggregate: ARC EMA.995 mean0.713623/1.266783; matched TF "
                   "mean0.716370/1.226177 wins both metrics on2/2 seeds; strong TF mean "
                   "0.711060/1.255792 wins BPC2/2 but token1/2 (mean ARC token+0.256pt), "
                   "matched TF beats strong TF both metrics on2/2 seeds",
                   ms["models"]["arc1024"]["n"] == 2 and
                   abs(ms["models"]["arc1024"]["metrics"]["ema0995_test_token_acc"]["mean"] - 0.713623046875) < 1e-12 and
                   abs(ms["models"]["arc1024"]["metrics"]["ema0995_test_bpc"]["mean"] - 1.266783016410567) < 1e-9 and
                   abs(ms["models"]["TF_match_H19_w1024"]["metrics"]["tf_test_token_acc"]["mean"] - 0.71636962890625) < 1e-12 and
                   abs(ms["models"]["TF_match_H19_w1024"]["metrics"]["tf_test_bpc"]["mean"] - 1.2261767731567956) < 1e-9 and
                   abs(ms["models"]["TF_strong_H19_w1024_lr2"]["metrics"]["tf_test_token_acc"]["mean"] - 0.7110595703125) < 1e-12 and
                   abs(ms["models"]["TF_strong_H19_w1024_lr2"]["metrics"]["tf_test_bpc"]["mean"] - 1.2557921050185037) < 1e-9 and
                   ms["comparisons"]["TF_match_H19_w1024_vs_ARC_EMA995"]["other_test_token_wins_of_2"] == 2 and
                   ms["comparisons"]["TF_match_H19_w1024_vs_ARC_EMA995"]["other_test_bpc_wins_of_2"] == 2 and
                   ms["comparisons"]["TF_strong_H19_w1024_lr2_vs_ARC_EMA995"]["other_test_token_wins_of_2"] == 1 and
                   ms["comparisons"]["TF_strong_H19_w1024_lr2_vs_ARC_EMA995"]["other_test_bpc_wins_of_2"] == 2 and
                   ms["comparisons"]["TF_match_H19_w1024_vs_ARC_EMA995"]["other_token_mean"] >
                   ms["comparisons"]["TF_match_H19_w1024_vs_ARC_EMA995"]["arc_ema995_token_mean"] and
                   ms["comparisons"]["TF_match_H19_w1024_vs_ARC_EMA995"]["other_bpc_mean"] <
                   ms["comparisons"]["TF_match_H19_w1024_vs_ARC_EMA995"]["arc_ema995_bpc_mean"]))

    arc_raw_t = ast["raw_test_token_acc_mean"]; arc_raw_b = ast["raw_test_bpc_mean"]
    arc_ema_t = ast["ema0995_test_token_acc_mean"]; arc_ema_b = ast["ema0995_test_bpc_mean"]
    m = tfs["n128_match1024"]; s = tfs["n128_strong1024"]
    checks.append(("ARC1024 fresh20MiB full-epoch raw0.708008/1.282000; EMA.995 0.712646/1.266429; "
                   "val raw0.696655/1.301602",
                   abs(arc_raw_t - 0.7080078125) < 1e-12 and
                   abs(arc_raw_b - 1.2819999553675827) < 1e-9 and
                   abs(arc_ema_t - 0.712646484375) < 1e-12 and
                   abs(arc_ema_b - 1.2664293340890673) < 1e-9 and
                   abs(ast["raw_val_token_acc_mean"] - 0.6966552734375) < 1e-12 and
                   abs(ast["raw_val_bpc_mean"] - 1.3016021079562985) < 1e-9))
    checks.append(("matched TF1024 0.716675/1.225941 beats ARC1024 EMA.995 both (+0.40pt/-0.0405 BPC); "
                   "strong TF1024 lr2 0.712769/1.251943 beats ARC both slightly (+0.012pt/-0.0145 BPC); "
                   "matched TF beats strong TF both",
                   abs(m["test_token_acc_mean"] - 0.7166748046875) < 1e-12 and
                   abs(m["test_bpc_mean"] - 1.2259412536653547) < 1e-9 and
                   abs(s["test_token_acc_mean"] - 0.7127685546875) < 1e-12 and
                   abs(s["test_bpc_mean"] - 1.2519432891514715) < 1e-9 and
                   m["test_token_acc_mean"] > arc_ema_t + 0.003 and
                   m["test_bpc_mean"] < arc_ema_b - 0.03 and
                   s["test_token_acc_mean"] > arc_ema_t and
                   s["test_bpc_mean"] < arc_ema_b - 0.01 and
                   m["test_token_acc_mean"] > s["test_token_acc_mean"] and
                   m["test_bpc_mean"] < s["test_bpc_mean"]))
    checks.append(("seed1 ARC1024 raw0.712769/1.280318 EMA.995 0.714600/1.267137; matched TF "
                   "0.716064/1.226412 wins both; strong TF 0.709351/1.259641 wins BPC but loses token "
                   "-> seed1 split, BPC2/2 vs ARC",
                   abs(s1a["raw_test_token_acc_mean"] - 0.7127685546875) < 1e-12 and
                   abs(s1a["raw_test_bpc_mean"] - 1.2803176210768428) < 1e-9 and
                   abs(s1a["ema0995_test_token_acc_mean"] - 0.714599609375) < 1e-12 and
                   abs(s1a["ema0995_test_bpc_mean"] - 1.2671366987320662) < 1e-9 and
                   abs(s1_tfs["n128_match1024"]["test_token_acc_mean"] - 0.716064453125) < 1e-12 and
                   abs(s1_tfs["n128_match1024"]["test_bpc_mean"] - 1.2264122926482366) < 1e-9 and
                   abs(s1_tfs["n128_strong1024"]["test_token_acc_mean"] - 0.7093505859375) < 1e-12 and
                   abs(s1_tfs["n128_strong1024"]["test_bpc_mean"] - 1.2596409208855361) < 1e-9 and
                   s1_tfs["n128_match1024"]["test_token_acc_mean"] > s1a["ema0995_test_token_acc_mean"] and
                   s1_tfs["n128_match1024"]["test_bpc_mean"] < s1a["ema0995_test_bpc_mean"] and
                   s1_tfs["n128_strong1024"]["test_token_acc_mean"] < s1a["ema0995_test_token_acc_mean"] and
                   s1_tfs["n128_strong1024"]["test_bpc_mean"] < s1a["ema0995_test_bpc_mean"]))
    checks.append(("context8 majority test0.72583 exceeds all neural models on fresh20MiB data",
                   all(x < base["baselines"]["context8_majority"]["test_eval"]["token_acc"]
                       for x in (arc_raw_t, arc_ema_t, m["test_token_acc_mean"],
                                 s["test_token_acc_mean"]))))
    # Cross-slice trend only (different fresh data slices; not a paired causal comparison).
    prior = json.loads((ROOT / "research" / "arc_tinystories_prefix128_v1" /
                        "arc_p128_arc1024_summary.json").read_text(encoding="utf-8"))["summary"]["1024"]
    checks.append(("fresh20MiB ARC EMA.995 improves over fresh16MiB ARC1024 EMA.995 "
                   "(0.702209/1.292193 ->0.712646/1.266429) as unpaired cross-slice trend, "
                   "but still loses to matched TF on new slice",
                   arc_ema_t > prior["ema0995_test_token_acc_mean"] + 0.005 and
                   arc_ema_b < prior["ema0995_test_bpc_mean"] - 0.015))
    spj = json.loads((HERE / "speed_bench_next128.json").read_text(encoding="utf-8"))
    checks.append(("speed rows ARC2, TF4, pairs4; ratios recompute exactly",
                   len(spj["arc"]) == 2 and len(spj["transformer"]) == 4 and
                   len(spj["pairs"]) == 4 and
                   all(abs(p["tf_speedup_vs_arc"] - p["arc_ms"] / p["tf_ms"]) < 1e-12
                       for p in spj["pairs"])))
    checks.append(("GPU speed fresh20MiB weights: TF match/strong batch1 7.80x/7.83x faster than "
                   "ARC1024, batch512 1.26x/1.30x faster; ARC still has no speed advantage",
                   all((p["tf_speedup_vs_arc"] > 7.0 if p["batch"] == 1 else
                        p["tf_speedup_vs_arc"] > 1.2) for p in spj["pairs"])))

    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad


if __name__ == "__main__":
    main()
