"""Verification for arc_math_guided_full_v1 (full math-init/penalty validation)."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent / "arc_tinystories_w768_lr8_v1"
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
BATCH = 4096
UPDATES = 8192
EPOCH = 33554432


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
                   base["n_train_windows"] == 33554432 and
                   abs(base["baselines"]["context8_majority"]["test_eval"]["token_acc"] - 0.7266845703125) < 1e-12))

    # Fixed-port / memory-block pilots.
    fixed = {}
    bad = []
    for tag, mode in (("pilot_identity", "identity"), ("pilot_neutral12", "neutral12")):
        rows = list(csv.DictReader((HERE / f"arc_{tag}_runs.csv").open(encoding="utf-8")))
        s = json.loads((HERE / f"arc_{tag}_summary.json").read_text(encoding="utf-8"))
        curves = json.loads((HERE / f"arc_{tag}_curves.json").read_text(encoding="utf-8"))
        st = s["summary"]["768"]
        fixed[tag] = st
        r = rows[0] if len(rows) == 1 else None
        if r is None or int(r["seed"]) != 0 or int(r["width"]) != 768 or \
           int(r["updates"]) != 1024 or int(r["epoch_windows"]) != 4194304 or \
           r["full_epoch"] != "False" or r["init_mode"] != mode or \
           abs(float(r["lr_hi"]) - 8e-4) > 1e-12:
            bad.append((tag, "protocol/init"))
        if len(curves) != 1 or len(curves[0]["curve"]) != 6:
            bad.append((tag, "curve"))
    checks.append(("fixed-port identity/neutral12 pilot protocol/summary/curve files present",
                   len(fixed) == 2 and not bad))
    checks.append(("fixed-port identity and neutral12 pilots collapse (val token<.5, BPC>2.5): negative",
                   fixed["pilot_identity"]["raw_val_token_acc_mean"] < 0.30 and
                   fixed["pilot_identity"]["raw_val_bpc_mean"] > 3.0 and
                   fixed["pilot_neutral12"]["raw_val_token_acc_mean"] < 0.50 and
                   fixed["pilot_neutral12"]["raw_val_bpc_mean"] > 2.5))

    # Full arms.
    full = {}
    bad = []
    for tag, scale, pen in (("mathfull_scale15", 1.5, 0.0),
                            ("mathfull_pen1e3", 1.0, 1e-3)):
        rows = list(csv.DictReader((HERE / f"arc_{tag}_runs.csv").open(encoding="utf-8")))
        s = json.loads((HERE / f"arc_{tag}_summary.json").read_text(encoding="utf-8"))
        curves = json.loads((HERE / f"arc_{tag}_curves.json").read_text(encoding="utf-8"))
        st = s["summary"]["768"]
        full[tag] = (st, rows)
        if len(rows) != 2 or tuple(sorted(int(r["seed"]) for r in rows)) != (0, 1):
            bad.append((tag, "rows"))
        for r in rows:
            if (int(r["width"]) != 768 or int(r["batch"]) != BATCH or
                    int(r["updates"]) != UPDATES or r["full_epoch"] != "True" or
                    int(r["epoch_windows"]) != EPOCH or r["codebook"] != "simplex15" or
                    int(r["out_bits"]) != 15 or int(r["prep_steps"]) != 4 or
                    int(r["horizon"]) != 19 or abs(float(r["sigma_scale"]) - 0.5) > 1e-12 or
                    abs(float(r["lr_hi"]) - 8e-4) > 1e-12 or
                    int(r["params"]) != 589824 or int(r["mac_per_prediction"]) != 11206656 or
                    r["init_mode"] != "orthogonal" or abs(float(r["init_scale"]) - scale) > 1e-12 or
                    abs(float(r["orth_penalty"]) - pen) > 1e-12):
                bad.append((tag, r["seed"], "protocol/init"))
            for tg in ("raw", "ema099", "ema0995"):
                for k in ("test_token_acc", "test_bpc", "val_token_acc", "val_bpc"):
                    if not np.isfinite(float(r[f"{tg}_{k}"])):
                        bad.append((tag, r["seed"], tg, k))
        for tg in ("raw", "ema099", "ema0995"):
            for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc"):
                vals = [float(r[f"{tg}_{metric}"]) for r in rows]
                if (abs(st[f"{tg}_{metric}_mean"] - float(np.mean(vals))) > 1e-12 or
                        abs(st[f"{tg}_{metric}_std"] - float(np.std(vals, ddof=1))) > 1e-12):
                    bad.append((tag, tg, metric))
        if len(curves) != 2 or any(len(c["curve"]) != 6 for c in curves):
            bad.append((tag, "curve"))
    checks.append(("full scale15/pen1e3 arms protocol/accounting/summary/curve finite",
                   len(full) == 2 and not bad))

    # Baseline same-seed0,1 reference from published lr8 study.
    brows = list(csv.DictReader((BASE / "arc_w768_lr8_arc_runs.csv").open(encoding="utf-8")))
    base01 = [r for r in brows if int(r["seed"]) in (0, 1)]
    assert len(base01) == 2
    def bmean(tg, metric):
        return float(np.mean([float(r[f"{tg}_{metric}"]) for r in base01]))
    s15, r15 = full["mathfull_scale15"]
    p3, r3 = full["mathfull_pen1e3"]
    checks.append(("scale1.5 full seeds0,1 is WORSE than baseline same-seed0,1 mean on "
                   "EMA.995 token+BPC and raw token+BPC (pilot validation gain does not transfer)",
                   s15["ema0995_test_token_acc_mean"] < bmean("ema0995", "test_token_acc") and
                   s15["ema0995_test_bpc_mean"] > bmean("ema0995", "test_bpc") and
                   s15["raw_test_token_acc_mean"] < bmean("raw", "test_token_acc") and
                   s15["raw_test_bpc_mean"] > bmean("raw", "test_bpc") and
                   s15["ema0995_test_token_acc_mean"] < 0.7050 and
                   s15["ema0995_test_bpc_mean"] > 1.2798))
    checks.append(("orth penalty1e-3 full seeds0,1 is WORSE than baseline same-seed0,1 mean on "
                   "EMA.99/EMA.995/raw token+BPC (pilot gain does not transfer)",
                   p3["ema099_test_token_acc_mean"] < bmean("ema099", "test_token_acc") and
                   p3["ema099_test_bpc_mean"] > bmean("ema099", "test_bpc") and
                   p3["ema0995_test_token_acc_mean"] < bmean("ema0995", "test_token_acc") and
                   p3["ema0995_test_bpc_mean"] > bmean("ema0995", "test_bpc") and
                   p3["raw_test_bpc_mean"] > bmean("raw", "test_bpc")))

    spj = json.loads((HERE / "speed_bench_mathfull.json").read_text(encoding="utf-8"))
    checks.append(("speed rows ARC8, TF6, pairs4",
                   len(spj["arc"]) == 8 and len(spj["transformer"]) == 6 and
                   len(spj["pairs"]) == 4))
    bad = []
    for pair in spj["pairs"]:
        if abs(pair["tf_speedup_vs_arc"] - pair["arc_ms"] / pair["tf_ms"]) > 1e-12:
            bad.append((pair["batch"], pair["arc"]))
    checks.append(("speed ratios recompute exactly", not bad))
    checks.append(("matched TF architecture >1.5x faster than both new ARC arms in both batches",
                   all(p["tf_speedup_vs_arc"] > 1.5 for p in spj["pairs"])))

    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    print("scale15", round(s15["raw_test_token_acc_mean"], 4), round(s15["raw_test_bpc_mean"], 4),
          round(s15["ema099_test_token_acc_mean"], 4), round(s15["ema099_test_bpc_mean"], 4),
          round(s15["ema0995_test_token_acc_mean"], 4), round(s15["ema0995_test_bpc_mean"], 4))
    print("pen1e3", round(p3["raw_test_token_acc_mean"], 4), round(p3["raw_test_bpc_mean"], 4),
          round(p3["ema099_test_token_acc_mean"], 4), round(p3["ema099_test_bpc_mean"], 4),
          round(p3["ema0995_test_token_acc_mean"], 4), round(p3["ema0995_test_bpc_mean"], 4))


if __name__ == "__main__":
    main()
