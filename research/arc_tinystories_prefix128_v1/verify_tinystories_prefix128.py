"""Verification for arc_tinystories_prefix128_v1 (fresh128MiB-prefix 16MiB train slice)."""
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
UPDATES = 4096
EPOCH = 16777216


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
    checks.append(("128MiB prefix fresh-split metadata/hash/baselines",
                   base["prefix_sha256"] == "7fdce72ef72919e8db78cc2580e100b4d0d17702fd70b261978480e8bad1a618" and
                   base["prefix_bytes"] == 134217728 and base["train_offset"] == 67108864 and
                   base["val_offset"] == 83886088 and base["test_offset"] == 117440520 and
                   base["n_train_windows"] == EPOCH and base["n_val_windows"] == 33554424 and
                   base["n_test_windows"] == 16777200 and
                   base["epoch_updates"] == {"batch2048": 8192, "batch4096": 4096, "batch8192": 2048} and
                   abs(base["baselines"]["unigram"]["test_eval"]["token_acc"] - 0.1973876953125) < 1e-12 and
                   abs(base["baselines"]["context8_majority"]["test_eval"]["token_acc"] - 0.71875) < 1e-12 and
                   base["baselines"]["context8_majority"]["test_eval"]["n_contexts_seen"] == 901477))

    # Strong lr sweep validation selection.
    lr = {}
    for tag in ("lr15", "lr2", "lr25"):
        s = json.loads((HERE / f"arc_pilot_strong_{tag}_summary.json").read_text(encoding="utf-8"))["summary"]["TF_strong_H19_w1024"]
        lr[tag] = s
    checks.append(("strong1024 lr sweep: lr2 lowest val BPC1.81787, lr1.5 higher val token but worse BPC; selected lr2",
                   lr["lr2"]["val_bpc_mean"] < lr["lr15"]["val_bpc_mean"] < lr["lr25"]["val_bpc_mean"] and
                   lr["lr15"]["val_token_acc_mean"] > lr["lr2"]["val_token_acc_mean"] and
                   abs(lr["lr2"]["val_bpc_mean"] - 1.81787) < 0.002))

    # ARC arms.
    arcs = {}
    bad = []
    for tag, w, lr_hi, lr_lo in (("p128_arc768", 768, 8e-4, 8e-5),
                                 ("p128_arc1024", 1024, 6e-4, 6e-5)):
        rows = list(csv.DictReader((HERE / f"arc_{tag}_runs.csv").open(encoding="utf-8")))
        s = json.loads((HERE / f"arc_{tag}_summary.json").read_text(encoding="utf-8"))
        curves = json.loads((HERE / f"arc_{tag}_curves.json").read_text(encoding="utf-8"))
        st = s["summary"][str(w)]
        arcs[tag] = (st, rows)
        if len(rows) != 2 or tuple(sorted(int(r["seed"]) for r in rows)) != (0, 1):
            bad.append((tag, "rows"))
        for r in rows:
            if (int(r["width"]) != w or int(r["batch"]) != BATCH or int(r["updates"]) != UPDATES or
                    r["full_epoch"] != "True" or int(r["epoch_windows"]) != EPOCH or
                    r["codebook"] != "simplex15" or int(r["out_bits"]) != 15 or
                    int(r["prep_steps"]) != 4 or int(r["horizon"]) != 19 or
                    abs(float(r["sigma_scale"]) - 0.5) > 1e-12 or
                    abs(float(r["lr_hi"]) - lr_hi) > 1e-12 or abs(float(r["lr_lo"]) - lr_lo) > 1e-12 or
                    int(r["params"]) != w * w or int(r["mac_per_prediction"]) != 19 * w * w):
                bad.append((tag, r["seed"], "protocol/accounting"))
            for tg in ("raw", "ema099", "ema0995"):
                for k in ("test_token_acc", "test_bpc", "val_token_acc", "val_bpc"):
                    if not np.isfinite(float(r[f"{tg}_{k}"])):
                        bad.append((tag, r["seed"], tg, k))
        if len(curves) != 2 or any(len(c["curve"]) != 6 for c in curves):
            bad.append((tag, "curve"))
        for tg in ("raw", "ema099", "ema0995"):
            for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc"):
                vals = [float(r[f"{tg}_{metric}"]) for r in rows]
                if abs(st[f"{tg}_{metric}_mean"] - float(np.mean(vals))) > 1e-12:
                    bad.append((tag, tg, metric))
    checks.append(("ARC768/ARC1024 fresh-split full-epoch protocol/accounting/summary/curves",
                   len(arcs) == 2 and not bad))

    # TF arms.
    tfs = {}
    bad = []
    specs = {
        "p128_match768": ("TF_match_H19_w768", 588892, 11227632, 6e-3, 6e-4),
        "p128_match1024": ("TF_match_H19_w1024", 1048112, 19965504, 3e-3, 3e-4),
        "p128_strong768": ("TF_strong_H19_w768", 884520, 16853760, 3e-3, 3e-4),
        "p128_strong1024": ("TF_strong_H19_w1024", 1572584, 29942784, 2e-3, 2e-4),
    }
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
            bad.append((tag, "protocol/accounting"))
        if len(curves) != 1 or len(curves[0]["curve"]) != 6:
            bad.append((tag, "curve"))
        if abs(st["test_token_acc_mean"] - float(r["test_token_acc"])) > 1e-12 or \
           abs(st["test_bpc_mean"] - float(r["test_bpc"])) > 1e-12:
            bad.append((tag, "summary"))
    checks.append(("four same-data TF768/1024 matched/strong arms protocol/summary/curves",
                   len(tfs) == 4 and not bad))

    a768, r768 = arcs["p128_arc768"]
    a1024, r1024 = arcs["p128_arc1024"]
    checks.append(("width1024 EMA.995 improves width768 EMA.995 on fresh slice (+0.35pt/-0.0166 BPC) at1.78x budget",
                   a1024["ema0995_test_token_acc_mean"] > a768["ema0995_test_token_acc_mean"] + 0.002 and
                   a1024["ema0995_test_bpc_mean"] < a768["ema0995_test_bpc_mean"] - 0.01 and
                   abs(a1024["mac_per_prediction"] / a768["mac_per_prediction"] - (1024 / 768) ** 2) < 0.01))
    checks.append(("ARC768 EMA beats matched TF768 both token+BPC on fresh slice",
                   a768["ema0995_test_token_acc_mean"] > tfs["p128_match768"]["test_token_acc_mean"] + 0.003 and
                   a768["ema0995_test_bpc_mean"] < tfs["p128_match768"]["test_bpc_mean"] - 0.005))
    checks.append(("ARC768 vs strong768: ARC token higher but strong768 BPC better -> split",
                   a768["ema0995_test_token_acc_mean"] > tfs["p128_strong768"]["test_token_acc_mean"] and
                   a768["ema0995_test_bpc_mean"] > tfs["p128_strong768"]["test_bpc_mean"] + 0.01))
    checks.append(("matched TF1024 beats ARC1024 EMA.995 both token+BPC and both ARC seeds",
                   tfs["p128_match1024"]["test_token_acc_mean"] > a1024["ema0995_test_token_acc_mean"] + 0.001 and
                   tfs["p128_match1024"]["test_bpc_mean"] < a1024["ema0995_test_bpc_mean"] - 0.02 and
                   all(float(tfs["p128_match1024"]["test_token_acc_mean"]) > float(r["ema0995_test_token_acc"]) and
                       float(tfs["p128_match1024"]["test_bpc_mean"]) < float(r["ema0995_test_bpc"]) for r in r1024)))
    checks.append(("stabilized strong1024 lr2 no collapse but still below matched TF1024; split vs ARC "
                   "(strong BPC better, ARC token higher)",
                   tfs["p128_strong1024"]["test_token_acc_mean"] < tfs["p128_match1024"]["test_token_acc_mean"] and
                   tfs["p128_strong1024"]["test_bpc_mean"] > tfs["p128_match1024"]["test_bpc_mean"] and
                   tfs["p128_strong1024"]["test_bpc_mean"] < a1024["ema0995_test_bpc_mean"] - 0.005 and
                   a1024["ema0995_test_token_acc_mean"] > tfs["p128_strong1024"]["test_token_acc_mean"]))
    checks.append(("context8 majority0.71875 exceeds all neural models",
                   all(x < base["baselines"]["context8_majority"]["test_eval"]["token_acc"]
                       for x in (a768["ema0995_test_token_acc_mean"], a1024["ema0995_test_token_acc_mean"],
                                 tfs["p128_match768"]["test_token_acc_mean"],
                                 tfs["p128_match1024"]["test_token_acc_mean"],
                                 tfs["p128_strong768"]["test_token_acc_mean"],
                                 tfs["p128_strong1024"]["test_token_acc_mean"]))))

    spj = json.loads((HERE / "speed_bench_p128.json").read_text(encoding="utf-8"))
    checks.append(("speed rows ARC8, TF8, pairs8",
                   len(spj["arc"]) == 8 and len(spj["transformer"]) == 8 and
                   len(spj["pairs"]) == 8))
    bad = []
    for pair in spj["pairs"]:
        if abs(pair["tf_speedup_vs_arc"] - pair["arc_ms"] / pair["tf_ms"]) > 1e-12:
            bad.append((pair["batch"], pair["tf"]))
    checks.append(("speed ratios recompute exactly", not bad))
    checks.append(("GPU speed: TF >5x faster batch1 and >1.1x faster batch512 for all 4 pairs",
                   all((p["tf_speedup_vs_arc"] > 5.0 if p["batch"] == 1 else
                        p["tf_speedup_vs_arc"] > 1.1) for p in spj["pairs"])))

    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    print("ARC768", round(a768["raw_test_token_acc_mean"], 4), round(a768["raw_test_bpc_mean"], 4),
          round(a768["ema099_test_token_acc_mean"], 4), round(a768["ema099_test_bpc_mean"], 4),
          round(a768["ema0995_test_token_acc_mean"], 4), round(a768["ema0995_test_bpc_mean"], 4))
    print("ARC1024", round(a1024["raw_test_token_acc_mean"], 4), round(a1024["raw_test_bpc_mean"], 4),
          round(a1024["ema099_test_token_acc_mean"], 4), round(a1024["ema099_test_bpc_mean"], 4),
          round(a1024["ema0995_test_token_acc_mean"], 4), round(a1024["ema0995_test_bpc_mean"], 4))
    for k in ("p128_match768", "p128_match1024", "p128_strong768", "p128_strong1024"):
        print(k, round(tfs[k]["test_token_acc_mean"], 4), round(tfs[k]["test_bpc_mean"], 4))


if __name__ == "__main__":
    main()
