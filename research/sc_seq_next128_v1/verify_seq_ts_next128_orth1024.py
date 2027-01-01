"""Verification for orthogonal-init w1024 full-epoch separate-W result."""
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
    rows = list(csv.DictReader((HERE / "seq_ts_next128_orth_lr06_runs.csv").open(encoding="utf-8")))
    summ = json.loads((HERE / "seq_ts_next128_orth_lr06_summary.json").read_text(encoding="utf-8"))
    s = summ["summary"]["seq_sep_w1024"]
    by = {int(r["seed"]): r for r in rows}
    bad = []
    for r in rows:
        if (int(r["width"]) != 1024 or int(r["params"]) != 2097152 or
                int(r["mac_per_prediction"]) != 28344320 or int(r["batch"]) != 4096 or
                int(r["updates"]) != 5120 or int(r["epoch_windows"]) != 20971520 or
                r["full_epoch"] != "True" or int(r["context"]) != 8 or
                int(r["horizon"]) != 27 or int(r["out_bits"]) != 15 or
                r["separate"] != "True" or r["init"] != "orth" or
                abs(float(r["lr_hi"]) - 6e-4) > 1e-12 or
                abs(float(r["lr_lo"]) - 6e-5) > 1e-12):
            bad.append((r["seed"], "protocol"))
        for k in ("val_bpc", "val_token_acc", "test_bpc", "test_token_acc"):
            if not np.isfinite(float(r[k])):
                bad.append((r["seed"], k))
    checks.append(("orth_lr06 w1024 seeds0,1 full-epoch protocol/accounting/finite",
                   len(rows) == 2 and sorted(by) == [0, 1] and not bad and
                   summ["init"] == "orth" and abs(summ["lr_hi"] - 6e-4) < 1e-12))
    checks.append(("orth_lr06 w1024 mean values exact: test token0.716064/BPB1.235338, "
                   "val token0.705322/BPB1.259731, wall1019.2s",
                   abs(s["test_token_acc_mean"] - 0.716064453125) < 1e-12 and
                   abs(s["test_bpc_mean"] - 1.2353377139012687) < 1e-9 and
                   abs(s["val_token_acc_mean"] - 0.705322265625) < 1e-12 and
                   abs(s["val_bpc_mean"] - 1.2597312064027812) < 1e-9 and
                   abs(s["wall_seconds_mean"] - 1019.1992914500006) < 1e-6 and
                   abs(s["test_token_acc_mean"] - float(np.mean([float(r["test_token_acc"]) for r in rows]))) < 1e-12 and
                   abs(s["test_bpc_mean"] - float(np.mean([float(r["test_bpc"]) for r in rows]))) < 1e-9))
    arc0 = (0.712646484375, 1.2664293340890673)
    arc1 = (0.714599609375, 1.2671366987320662)
    m0 = (0.7166748046875, 1.2259412536653547)
    m1 = (0.716064453125, 1.2264122926482366)
    st0 = (0.7127685546875, 1.2519432891514715)
    st1 = (0.7093505859375, 1.2596409208855361)
    checks.append(("orth w1024 beats packed ARC1024 EMA.995 and strong TF1024 both metrics "
                   "both seeds; but 2x params,1.423x MAC,wall1019s=2.78x matched TF",
                   float(by[0]["test_token_acc"]) > arc0[0] and float(by[0]["test_bpc"]) < arc0[1] and
                   float(by[1]["test_token_acc"]) > arc1[0] and float(by[1]["test_bpc"]) < arc1[1] and
                   float(by[0]["test_token_acc"]) > st0[0] and float(by[0]["test_bpc"]) < st0[1] and
                   float(by[1]["test_token_acc"]) > st1[0] and float(by[1]["test_bpc"]) < st1[1]))
    checks.append(("orth w1024 vs matched TF1024: token mean0.716064 loses mean to0.716370 "
                   "(seed0 loses0.715942<0.716675, seed1 wins0.716187>0.716064 ->1/2 split); "
                   "BPC loses both seeds (1.233376/1.237299 vs1.225941/1.226412, mean +0.00916); "
                   "context8-majority0.725830 still above; wall1019s=2.78x matched TF367s",
                   s["test_token_acc_mean"] < 0.716370 and
                   float(by[0]["test_token_acc"]) < m0[0] and float(by[1]["test_token_acc"]) > m1[0] and
                   float(by[0]["test_bpc"]) > m0[1] and float(by[1]["test_bpc"]) > m1[1] and
                   abs(s["test_bpc_mean"] - 1.226177) < 0.0095 and
                   s["test_token_acc_mean"] < 0.725830078125 and
                   s["wall_seconds_mean"] > 366.8 * 2.7 and
                   abs(s["mac_per_prediction"] / 19922944 - 1.42267) < 0.001))
    checks.append(("orth w1024 fixes normal-init lr1e-3 collapse (mean test0.3248/3.1473 in prior "
                   "run ->0.716064/1.235338) and improves BPC vs orth w724 (1.258395->1.235338, "
                   "-0.0231) while token slightly lower (0.716492->0.716064), indicating width scaling "
                   "continues improving calibration/BPC closer to matched TF but still no win",
                   s["test_bpc_mean"] < 1.258395 - 0.02 and
                   s["test_token_acc_mean"] > 0.715 and
                   s["test_token_acc_mean"] < 0.716492 and
                   s["test_bpc_mean"] > 1.226177))
    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
