"""Verification for arc_tinystories_nextnext128_v1 (fresh bytes256-384MiB, 24MiB train)."""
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
UPDATES = 6144
EPOCH = 25165824
CHUNK_SHA = "0e73be722872036f7a80e7111a9a534e838c281190a9705e12869b17883ef2d6"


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
    checks.append(("nextnext128MiB chunk fresh24MiB-split metadata/hash/baselines",
                   base["prefix_sha256"] == CHUNK_SHA and
                   base["prefix_bytes"] == 134217728 and
                   base["chunk_global_offset"] == 268435456 and
                   base["train_offset"] == 0 and base["val_offset"] == 67108864 and
                   base["test_offset"] == 100663296 and base["train_chars"] == 25165832 and
                   base["val_chars"] == 33554432 and base["test_chars"] == 33554432 and
                   base["n_train_windows"] == EPOCH and base["n_val_windows"] == 33554424 and
                   base["n_test_windows"] == 33554424 and
                   base["epoch_updates"] == {"batch2048": 12288, "batch4096": 6144, "batch8192": 3072} and
                   abs(base["baselines"]["unigram"]["test_eval"]["token_acc"] - 0.1868896484375) < 1e-12 and
                   abs(base["baselines"]["unigram"]["test_eval"]["bpc_smoothed_unigram"] - 3.617557110279394) < 1e-9 and
                   abs(base["baselines"]["context8_majority"]["test_eval"]["token_acc"] - 0.7203369140625) < 1e-12 and
                   base["baselines"]["context8_majority"]["test_eval"]["n_contexts_seen"] == 1066942 and
                   abs(base["baselines"]["context8_majority"]["test_eval"]["seen_fraction"] - 0.98046875) < 1e-12 and
                   abs(base["baselines"]["context8_majority"]["test_eval"]["seen_token_acc"] - 0.7309511952191236) < 1e-12))

    arc_rows = list(csv.DictReader((HERE / "arc_nn128_arc1024_runs.csv").open(encoding="utf-8")))
    arc_sum = json.loads((HERE / "arc_nn128_arc1024_summary.json").read_text(encoding="utf-8"))
    arc_curves = json.loads((HERE / "arc_nn128_arc1024_curves.json").read_text(encoding="utf-8"))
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
    checks.append(("ARC1024 nextnext24MiB full-epoch protocol/accounting/summary/curve", not bad))

    tfs = {}
    specs = {
        "nn128_match1024": ("TF_match_H19_w1024", 1048112, 19965504, 3e-3, 3e-4),
        "nn128_strong1024": ("TF_strong_H19_w1024", 1572584, 29942784, 2e-3, 2e-4),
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
    checks.append(("same-data TF match1024/strong1024 lr2 (validation-selected on prior fresh slice) "
                   "nextnext24MiB protocol/summary/curves", len(tfs) == 2 and not bad))

    m = tfs["nn128_match1024"]; s = tfs["nn128_strong1024"]
    arc_raw_t = ast["raw_test_token_acc_mean"]; arc_raw_b = ast["raw_test_bpc_mean"]
    arc_ema_t = ast["ema0995_test_token_acc_mean"]; arc_ema_b = ast["ema0995_test_bpc_mean"]
    checks.append(("ARC1024 nextnext24MiB raw0.704834/1.273825, EMA.995 0.705322/1.262543, "
                   "val raw0.708862/1.281696",
                   abs(arc_raw_t - 0.704833984375) < 1e-12 and
                   abs(arc_raw_b - 1.2738248460501445) < 1e-9 and
                   abs(arc_ema_t - 0.705322265625) < 1e-12 and
                   abs(arc_ema_b - 1.2625433860928224) < 1e-9 and
                   abs(ast["raw_val_token_acc_mean"] - 0.7088623046875) < 1e-12 and
                   abs(ast["raw_val_bpc_mean"] - 1.2816957180582063) < 1e-9))
    checks.append(("nextnext24MiB SPLIT: ARC EMA.995 token0.705322 beats matched TF0.702393 "
                   "(+0.29pt) and strong TF0.702759(+0.26pt), but loses BPC to both "
                   "(1.262543 vs1.229439 matched /1.248057 strong); matched vs strong splits "
                   "(strong token+0.037pt, matched BPC-0.0186); context8-majority0.720337 still above all",
                   abs(m["test_token_acc_mean"] - 0.702392578125) < 1e-12 and
                   abs(m["test_bpc_mean"] - 1.2294385961130598) < 1e-9 and
                   abs(s["test_token_acc_mean"] - 0.7027587890625) < 1e-12 and
                   abs(s["test_bpc_mean"] - 1.248057018687756) < 1e-9 and
                   arc_ema_t > m["test_token_acc_mean"] + 0.002 and
                   arc_ema_t > s["test_token_acc_mean"] + 0.002 and
                   arc_ema_b > m["test_bpc_mean"] + 0.03 and
                   arc_ema_b > s["test_bpc_mean"] + 0.01 and
                   s["test_token_acc_mean"] > m["test_token_acc_mean"] and
                   m["test_bpc_mean"] < s["test_bpc_mean"] and
                   base["baselines"]["context8_majority"]["test_eval"]["token_acc"] >
                   max(arc_ema_t, m["test_token_acc_mean"], s["test_token_acc_mean"])))
    checks.append(("cross-slice unpaired next12820MiB ARC EMA.995 0.713623/1.266783 vs "
                   "nextnext24MiB 0.705322/1.262543: token worse -0.83pt, BPC slightly better "
                   "-0.00424; mixed and different fresh chunk",
                   arc_ema_t < 0.713623046875 and arc_ema_b < 1.266783016410567))
    spj = json.loads((HERE / "speed_bench_nextnext128.json").read_text(encoding="utf-8"))
    checks.append(("speed rows ARC2/TF4/pairs4 and ratios recompute exactly",
                   len(spj["arc"]) == 2 and len(spj["transformer"]) == 4 and
                   len(spj["pairs"]) == 4 and
                   all(abs(p["tf_speedup_vs_arc"] - p["arc_ms"] / p["tf_ms"]) < 1e-12
                       for p in spj["pairs"])))
    checks.append(("GPU speed nextnext24MiB: TF match/strong batch1 8.23x/8.58x faster than ARC1024, "
                   "batch512 1.21x/1.27x faster; no ARC speed advantage",
                   all((p["tf_speedup_vs_arc"] > 8.0 if p["batch"] == 1 else
                        p["tf_speedup_vs_arc"] > 1.2) for p in spj["pairs"])))

    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad


if __name__ == "__main__":
    main()
