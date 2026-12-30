"""Verification for arc_math_guided_init_v1 (math-guided init/spectral pilots)."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent / "arc_tinystories_w768_scale_v1"
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    eq = json.loads((HERE / "fast_backend_equivalence.json").read_text(encoding="utf-8"))
    checks.append(("fast phi backend equivalence reused (forward/loss0, grad<=1e-15)",
                   eq["pass"] and eq["forward_max_abs_diff"] == 0.0 and
                   eq["nll_loss_abs_diff"] == 0.0 and eq["nll_grad_max_abs_diff"] <= 1e-15))
    base = json.loads((HERE / "data_baselines_train64.json").read_text(encoding="utf-8"))
    checks.append(("same64MiB prefix data metadata/baselines",
                   base["n_tshortest"] if False else
                   (base["prefix_sha256"] == "3de351018966076ad64a13c14f26cd55b26f7d165f2d2e3f39ccb5691b396649" and
                    base["n_train_windows"] == 33554432 and
                    abs(base["baselines"]["context8_majority"]["test_eval"]["token_acc"] - 0.7266845703125) < 1e-12)))
    pilots = {}
    bad = []
    expected = {
        "pilot_scale05": ("orthogonal", 0.5, 0.0),
        "pilot_scale15": ("orthogonal", 1.5, 0.0),
        "pilot_pen1e4": ("orthogonal", 1.0, 1e-4),
        "pilot_pen1e3": ("orthogonal", 1.0, 1e-3),
    }
    for tag, (mode, scale, pen) in expected.items():
        rows = list(csv.DictReader((HERE / f"arc_{tag}_runs.csv").open(encoding="utf-8")))
        s = json.loads((HERE / f"arc_{tag}_summary.json").read_text(encoding="utf-8"))
        curves = json.loads((HERE / f"arc_{tag}_curves.json").read_text(encoding="utf-8"))
        st = s["summary"]["768"]
        pilots[tag] = st
        if len(rows) != 1 or int(rows[0]["seed"]) != 0:
            bad.append((tag, "row"))
        r = rows[0]
        if (int(r["width"]) != 768 or int(r["batch"]) != 4096 or int(r["updates"]) != 1024 or
                r["full_epoch"] != "False" or int(r["epoch_windows"]) != 4194304 or
                r["codebook"] != "simplex15" or int(r["prep_steps"]) != 4 or int(r["horizon"]) != 19 or
                abs(float(r["sigma_scale"]) - 0.5) > 1e-12 or
                abs(float(r["lr_hi"]) - 8e-4) > 1e-12 or
                int(r["params"]) != 589824 or int(r["mac_per_prediction"]) != 11206656 or
                r["init_mode"] != mode or abs(float(r["init_scale"]) - scale) > 1e-12 or
                abs(float(r["orth_penalty"]) - pen) > 1e-12):
            bad.append((tag, "protocol/init"))
        for k in ("raw_val_token_acc", "raw_val_bpc", "raw_test_token_acc",
                  "raw_test_bpc", "ema099_test_token_acc", "ema099_test_bpc"):
            if not np.isfinite(float(r[k])):
                bad.append((tag, k))
        if abs(st["raw_test_token_acc_mean"] - float(r["raw_test_token_acc"])) > 1e-12:
            bad.append((tag, "summary"))
        if len(curves) != 1 or len(curves[0]["curve"]) != 6:
            bad.append((tag, "curve"))
    checks.append(("4 math-guided pilot tags protocol/init/summary/curve/files finite",
                   len(pilots) == 4 and not bad))

    brow = [r for r in csv.DictReader((BASE / "arc_pilot_lr8e4_runs.csv").open(encoding="utf-8"))
            if int(r["seed"]) == 0][0]
    bs = json.loads((BASE / "arc_pilot_lr8e4_summary.json").read_text(encoding="utf-8"))["summary"]["768"]
    bvt, bvb = float(brow["raw_val_token_acc"]), float(brow["raw_val_bpc"])
    btt, btb = float(brow["raw_test_token_acc"]), float(brow["raw_test_bpc"])
    bat, bab = float(brow["ema099_test_token_acc"]), float(brow["ema099_test_bpc"])
    checks.append(("baseline prior orth scale1.0 no penalty seed0 pilot values present",
                   abs(bvt - 0.665771) < 0.001 and abs(bvb - 1.498547) < 0.001))

    checks.append(("init-scale0.5 collapses validation (val0.578/1.926 vs base0.666/1.499): negative",
                   pilots["pilot_scale05"]["raw_val_token_acc_mean"] < 0.60 and
                   pilots["pilot_scale05"]["raw_val_bpc_mean"] > 1.80 and
                   pilots["pilot_scale05"]["raw_val_token_acc_mean"] < bvt - 0.05))
    checks.append(("init-scale1.5 improves validation token+BPC (+0.45pt/-0.0041 BPC) but test BPC/EMA BPC "
                   "worsen -> mixed; validation-selected candidate needs full multi-seed confirmation",
                   pilots["pilot_scale15"]["raw_val_token_acc_mean"] > bvt + 0.003 and
                   pilots["pilot_scale15"]["raw_val_bpc_mean"] < bvb and
                   pilots["pilot_scale15"]["raw_test_token_acc_mean"] > btt and
                   pilots["pilot_scale15"]["raw_test_bpc_mean"] > btb + 0.005 and
                   pilots["pilot_scale15"]["ema099_test_bpc_mean"] > bab + 0.005))
    checks.append(("orth penalty1e-4 near-neutral/mixed (validation token slightly lower, test/EMA BPC tiny better)",
                   pilots["pilot_pen1e4"]["raw_val_token_acc_mean"] < bvt and
                   abs(pilots["pilot_pen1e4"]["raw_val_bpc_mean"] - bvb) < 0.002 and
                   pilots["pilot_pen1e4"]["raw_test_bpc_mean"] < btb + 0.001 and
                   pilots["pilot_pen1e4"]["ema099_test_bpc_mean"] < bab + 0.001))
    checks.append(("orth penalty1e-3 improves validation slightly and test BPC but test/EMA token mixed; not promoted",
                   pilots["pilot_pen1e3"]["raw_val_token_acc_mean"] > bvt and
                   pilots["pilot_pen1e3"]["raw_val_bpc_mean"] < bvb and
                   pilots["pilot_pen1e3"]["raw_test_bpc_mean"] < btb and
                   pilots["pilot_pen1e3"]["raw_test_token_acc_mean"] < btt and
                   pilots["pilot_pen1e3"]["ema099_test_token_acc_mean"] < bat and
                   pilots["pilot_pen1e3"]["ema099_test_bpc_mean"] < bab))

    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    for tag in sorted(pilots):
        st = pilots[tag]
        print(tag, round(st["raw_val_token_acc_mean"], 5), round(st["raw_val_bpc_mean"], 5),
              round(st["raw_test_token_acc_mean"], 5), round(st["raw_test_bpc_mean"], 5),
              round(st["ema099_test_token_acc_mean"], 5), round(st["ema099_test_bpc_mean"], 5))


if __name__ == "__main__":
    main()
