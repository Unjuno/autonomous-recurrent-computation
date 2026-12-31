"""Verification for orthogonal-init full-epoch w724 separate-W result."""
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
    rows = list(csv.DictReader((HERE / "seq_ts_next128_orth_lr10_runs.csv").open(encoding="utf-8")))
    summ = json.loads((HERE / "seq_ts_next128_orth_lr10_summary.json").read_text(encoding="utf-8"))
    s = summ["summary"]["seq_sep_w724"]
    by = {int(r["seed"]): r for r in rows}
    bad = []
    for r in rows:
        if (int(r["width"]) != 724 or int(r["params"]) != 1048352 or
                int(r["mac_per_prediction"]) != 14175920 or int(r["batch"]) != 4096 or
                int(r["updates"]) != 5120 or int(r["epoch_windows"]) != 20971520 or
                r["full_epoch"] != "True" or int(r["context"]) != 8 or
                int(r["horizon"]) != 27 or int(r["out_bits"]) != 15 or
                r["separate"] != "True" or r["init"] != "orth" or
                abs(float(r["lr_hi"]) - 1e-3) > 1e-12 or
                abs(float(r["lr_lo"]) - 1e-4) > 1e-12):
            bad.append((r["seed"], "protocol"))
        for k in ("val_bpc", "val_token_acc", "test_bpc", "test_token_acc"):
            if not np.isfinite(float(r[k])):
                bad.append((r["seed"], k))
    checks.append(("orth_lr10 w724 seeds0,1 full-epoch protocol/accounting/finite",
                   len(rows) == 2 and sorted(by) == [0, 1] and not bad and
                   summ["init"] == "orth" and abs(summ["lr_hi"] - 1e-3) < 1e-12))
    checks.append(("orth_lr10 mean values exact: test token0.716492/BPB1.258395, "
                   "val token0.703674/BPB1.267080, wall638.2s",
                   abs(s["test_token_acc_mean"] - 0.71649169921875) < 1e-12 and
                   abs(s["test_bpc_mean"] - 1.2583946593549744) < 1e-9 and
                   abs(s["val_token_acc_mean"] - 0.70367431640625) < 1e-12 and
                   abs(s["val_bpc_mean"] - 1.2670799847657153) < 1e-9 and
                   abs(s["wall_seconds_mean"] - 638.2461878500035) < 1e-6 and
                   abs(s["test_token_acc_mean"] - float(np.mean([float(r["test_token_acc"]) for r in rows]))) < 1e-12 and
                   abs(s["test_bpc_mean"] - float(np.mean([float(r["test_bpc"]) for r in rows]))) < 1e-9))
    arc0 = (0.712646484375, 1.2664293340890673)
    arc1 = (0.714599609375, 1.2671366987320662)
    m0 = (0.7166748046875, 1.2259412536653547)
    m1 = (0.716064453125, 1.2264122926482366)
    st0 = (0.7127685546875, 1.2519432891514715)
    st1 = (0.7093505859375, 1.2596409208855361)
    checks.append(("full orth w724 beats packed ARC1024 EMA.995 on BOTH metrics on BOTH seeds "
                   "(seed0 0.7157/1.2554 vs0.7126/1.2664; seed1 0.7173/1.2614 vs0.7146/1.2671) "
                   "with params1048352~ARC1048576, MAC0.7116x, wall638s vs724s (0.882x); "
                   "fixes normal-init collapse (mean0.5724/1.9718 ->0.7165/1.2584)",
                   float(by[0]["test_token_acc"]) > arc0[0] and float(by[0]["test_bpc"]) < arc0[1] and
                   float(by[1]["test_token_acc"]) > arc1[0] and float(by[1]["test_bpc"]) < arc1[1] and
                   s["params"] == 1048352 and s["mac_per_prediction"] == 14175920 and
                   s["mac_per_prediction"] / 19922944 < 0.712 and
                   s["wall_seconds_mean"] < 723.8 * 0.95 and
                   s["test_token_acc_mean"] > 0.572388 + 0.1 and
                   s["test_bpc_mean"] < 1.971822 - 0.5))
    checks.append(("orth w724 vs GPT/hard baselines: token mean0.716492 > matched TF0.716370 "
                   "(seed split1/2, seed0 loses/seed1 wins) and beats strong TF0.711060 both seeds; "
                   "BPC loses to matched TF1.226177 both seeds (+0.0322) and narrowly to strong TF "
                   "1.255792 both seeds (+0.0026); context8-majority0.725830 still above; "
                   "wall638s is1.74x matched TF367s and1.56x strong TF408s",
                   s["test_token_acc_mean"] > 0.716370 and
                   float(by[0]["test_token_acc"]) < m0[0] and float(by[1]["test_token_acc"]) > m1[0] and
                   float(by[0]["test_bpc"]) > m0[1] and float(by[1]["test_bpc"]) > m1[1] and
                   float(by[0]["test_token_acc"]) > st0[0] and float(by[1]["test_token_acc"]) > st1[0] and
                   float(by[0]["test_bpc"]) > st0[1] and float(by[1]["test_bpc"]) > st1[1] and
                   s["test_token_acc_mean"] < 0.725830078125 and
                   s["wall_seconds_mean"] > 366.8 * 1.5))
    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
