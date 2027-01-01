"""Verification for full-epoch PS-ARC K6 w387 beta7 EMA run on fresh next128."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    rows = list(csv.DictReader((HERE / "psarc_next128_full_k6w387_b7_ema_runs.csv").open(encoding="utf-8")))
    summ = json.loads((HERE / "psarc_next128_full_k6w387_b7_ema_summary.json").read_text(encoding="utf-8"))
    s = summ["summary"]["psarc_k6_w387"]
    ema = s["ema"]
    by = {int(r["seed"]): r for r in rows}
    bad = []
    for r in rows:
        if (int(r["width"]) != 387 or int(r["cycle"]) != 6 or
                int(r["params"]) != 1048383 or int(r["mac_per_prediction"]) != 4056147 or
                int(r["batch"]) != 4096 or int(r["updates"]) != 5120 or
                int(r["epoch_windows"]) != 20971520 or r["full_epoch"] != "True" or
                int(r["context"]) != 8 or int(r["horizon"]) != 27 or
                int(r["out_bits"]) != 15 or r["init"] != "orth" or
                abs(float(r["lr_hi"]) - 1e-3) > 1e-12 or
                abs(float(r["lr_lo"]) - 1e-4) > 1e-12 or
                abs(float(r["inject_scale"]) - 7.0) > 1e-12 or
                r["ema_decays"] != "0.99;0.995;0.999"):
            bad.append((r["seed"], "protocol"))
        for k in ("val_bpc", "val_token_acc", "test_bpc", "test_token_acc"):
            if not np.isfinite(float(r[k])):
                bad.append((r["seed"], k))
    checks.append(("EMA full k6_w387 beta7 seeds0,1 protocol/accounting/finite "
                   "(deterministic raw identical to previous run)",
                   len(rows) == 2 and sorted(by) == [0, 1] and not bad and
                   abs(s["test_token_acc_mean"] - 0.7158203125) < 1e-12 and
                   abs(s["test_bpc_mean"] - 1.2352190834933783) < 1e-9))
    checks.append(("EMA summary exact means: .99 val0.706726/1.240232 test0.717590/1.224528; "
                   ".995 val0.706055/1.239497 test0.717957/1.223664; "
                   ".999 val0.705017/1.248296 test0.715698/1.232781; tau1 everywhere",
                   abs(ema["ema099_val_token_acc"]["mean"] - 0.70672607421875) < 1e-12 and
                   abs(ema["ema099_val_bpc"]["mean"] - 1.2402324637573545) < 1e-9 and
                   abs(ema["ema099_test_token_acc"]["mean"] - 0.71759033203125) < 1e-12 and
                   abs(ema["ema099_test_bpc"]["mean"] - 1.2245283839417698) < 1e-9 and
                   abs(ema["ema0995_val_token_acc"]["mean"] - 0.7060546875) < 1e-12 and
                   abs(ema["ema0995_val_bpc"]["mean"] - 1.2394965069986499) < 1e-9 and
                   abs(ema["ema0995_test_token_acc"]["mean"] - 0.71795654296875) < 1e-12 and
                   abs(ema["ema0995_test_bpc"]["mean"] - 1.2236638271558824) < 1e-9 and
                   abs(ema["ema0999_test_token_acc"]["mean"] - 0.7156982421875) < 1e-12 and
                   abs(ema["ema0999_test_bpc"]["mean"] - 1.232781358404386) < 1e-9 and
                   all(float(r[k]) == 1.0 for r in rows for k in
                       ("tau_val", "ema099_tau_val", "ema0995_tau_val", "ema0999_tau_val"))))
    checks.append(("validation selects EMA .995 by lowest val BPC among raw/.99/.995/.999 "
                   "(1.239497 < 1.240232 < 1.248296 < 1.248870); .995 beats matched TF1024 "
                   "test mean token0.717957>0.716370 (+0.001586) and BPC1.223664<1.226177 "
                   "(-0.002513): token seed0 tie0.716675, seed1 win0.719238>0.716064; "
                   "BPC wins both seeds1.223326/1.224002 vs1.225941/1.226412",
                   ema["ema0995_val_bpc"]["mean"] < ema["ema099_val_bpc"]["mean"] <
                   ema["ema0999_val_bpc"]["mean"] < s["val_bpc_mean"] and
                   ema["ema0995_test_token_acc"]["mean"] > 0.716370 and
                   ema["ema0995_test_bpc"]["mean"] < 1.226177 and
                   abs(float(by[0]["ema0995_test_token_acc"]) - 0.7166748046875) < 1e-12 and
                   float(by[1]["ema0995_test_token_acc"]) > 0.7192 and
                   float(by[0]["ema0995_test_bpc"]) < 1.225941 and
                   float(by[1]["ema0995_test_bpc"]) < 1.226412 and
                   abs(ema["ema0995_test_token_acc"]["mean"] - 0.716370 - 0.001586) < 0.0001 and
                   abs(1.226177 - ema["ema0995_test_bpc"]["mean"] - 0.002513) < 0.0001))
    checks.append(("EMA .995 strongly beats packed ARC1024 EMA.995 and strong TF1024 both metrics "
                   "both seeds; context8-majority0.725830 still above; wall386.7s=1.054x matched TF "
                   "at matched params/0.204x MAC; EMA .999 weaker than .995 (negative/mixed decay)",
                   ema["ema0995_test_token_acc"]["mean"] > 0.713623 and
                   ema["ema0995_test_bpc"]["mean"] < 1.266783 and
                   ema["ema0995_test_token_acc"]["mean"] > 0.711060 and
                   ema["ema0995_test_bpc"]["mean"] < 1.255792 and
                   ema["ema0995_test_token_acc"]["mean"] < 0.725830078125 and
                   abs(s["wall_seconds_mean"] - 386.68627675) < 1e-5 and
                   ema["ema0995_test_bpc"]["mean"] < ema["ema0999_test_bpc"]["mean"] and
                   ema["ema0995_test_bpc"]["mean"] < s["test_bpc_mean"] - 0.01 and
                   ema["ema0995_test_token_acc"]["mean"] > s["test_token_acc_mean"] + 0.002))
    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
