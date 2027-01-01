"""Verification for full-epoch PS-ARC K6 w387 beta7 on fresh next128."""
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
    rows = list(csv.DictReader((HERE / "psarc_next128_full_k6w387_b7_runs.csv").open(encoding="utf-8")))
    summ = json.loads((HERE / "psarc_next128_full_k6w387_b7_summary.json").read_text(encoding="utf-8"))
    s = summ["summary"]["psarc_k6_w387"]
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
                abs(float(r["inject_scale"]) - 7.0) > 1e-12):
            bad.append((r["seed"], "protocol"))
        for k in ("val_bpc", "val_token_acc", "test_bpc", "test_token_acc"):
            if not np.isfinite(float(r[k])):
                bad.append((r["seed"], k))
    checks.append(("full k6_w387 beta7 seeds0,1 protocol/accounting/finite",
                   len(rows) == 2 and sorted(by) == [0, 1] and not bad and
                   abs(summ["inject_scale"] - 7.0) < 1e-12 and
                   summ["init"] == "orth" and abs(summ["lr_hi"] - 1e-3) < 1e-12))
    checks.append(("full k6_w387 beta7 mean values exact: test token0.715820/BPB1.235219, "
                   "val token0.705017/BPB1.248870, wall406.4s, tau1 no calibration change",
                   abs(s["test_token_acc_mean"] - 0.7158203125) < 1e-12 and
                   abs(s["test_bpc_mean"] - 1.2352190834933783) < 1e-9 and
                   abs(s["val_token_acc_mean"] - 0.70501708984375) < 1e-12 and
                   abs(s["val_bpc_mean"] - 1.2488700774186254) < 1e-9 and
                   abs(s["wall_seconds_mean"] - 406.4199091999908) < 1e-6 and
                   all(float(r["tau_val"]) == 1.0 for r in rows) and
                   all(abs(float(r["test_bpc_cal"]) - float(r["test_bpc"])) < 1e-12 for r in rows)))
    arc0 = (0.712646484375, 1.2664293340890673)
    arc1 = (0.714599609375, 1.2671366987320662)
    m0 = (0.7166748046875, 1.2259412536653547)
    m1 = (0.716064453125, 1.2264122926482366)
    st0 = (0.7127685546875, 1.2519432891514715)
    st1 = (0.7093505859375, 1.2596409208855361)
    checks.append(("full k6_w387 beta7 beats packed ARC1024 EMA.995 both metrics both seeds at "
                   "matched params and MAC0.204x/wall406s vs724s; beats strong TF1024 both metrics "
                   "both seeds with0.667x params/0.135x MAC/wall~same",
                   float(by[0]["test_token_acc"]) > arc0[0] and float(by[0]["test_bpc"]) < arc0[1] and
                   float(by[1]["test_token_acc"]) > arc1[0] and float(by[1]["test_bpc"]) < arc1[1] and
                   float(by[0]["test_token_acc"]) > st0[0] and float(by[0]["test_bpc"]) < st0[1] and
                   float(by[1]["test_token_acc"]) > st1[0] and float(by[1]["test_bpc"]) < st1[1] and
                   abs(s["mac_per_prediction"] / 19922944 - 0.2036) < 0.001 and
                   abs(s["wall_seconds_mean"] / 723.8 - 0.5615) < 0.01 and
                   s["mac_per_prediction"] / 29942784 < 0.136))
    checks.append(("full k6_w387 beta7 vs matched TF1024: token mean0.715820 loses narrowly0.716370 "
                   "(s0 loses,s1 wins ->1/2); test BPC loses both seeds mean+0.00904; BUT validation "
                   "beats TF on both val token and BPC (0.705017/1.248870 vs0.702271/1.249248); "
                   "context-majority0.725830 above; wall406.4s=1.108x matched TF despite0.204x MAC",
                   s["test_token_acc_mean"] < 0.716370 and
                   float(by[0]["test_token_acc"]) < m0[0] and float(by[1]["test_token_acc"]) > m1[0] and
                   float(by[0]["test_bpc"]) > m0[1] and float(by[1]["test_bpc"]) > m1[1] and
                   abs(s["test_bpc_mean"] - 1.226177 - 0.00904) < 0.001 and
                   s["val_token_acc_mean"] > 0.702271 and
                   s["val_bpc_mean"] < 1.249248 and
                   s["test_token_acc_mean"] < 0.725830078125 and
                   abs(s["wall_seconds_mean"] / 366.8 - 1.108) < 0.01 and
                   abs(s["mac_per_prediction"] / 19922944 - 0.2036) < 0.001))
    checks.append(("full k6_w387 beta7 efficiency tradeoffs: beats k3_w512 beta1 on token+BPC "
                   "(+0.00153/-0.00992) at same ~params, MAC0.572x and wall~same; matches k1_w1024 "
                   "BPC (-0.00012) at half params/0.143x MAC/0.399x wall; vs k1_w724 BPC -0.02318 "
                   "at token -0.00067, MAC0.286x/wall0.637x",
                   s["test_token_acc_mean"] > 0.714294 + 0.001 and
                   s["test_bpc_mean"] < 1.245144 - 0.009 and
                   abs(s["mac_per_prediction"] / 7094272 - 0.5717) < 0.005 and
                   abs(s["test_bpc_mean"] - 1.235338) < 0.0005 and
                   abs(s["test_token_acc_mean"] - 0.716064) < 0.001 and
                   s["params"] == 1048383 and
                   abs(s["mac_per_prediction"] / 28344320 - 0.1431) < 0.002 and
                   abs(s["wall_seconds_mean"] / 1019.199 - 0.3988) < 0.005 and
                   s["test_bpc_mean"] < 1.258395 - 0.02 and
                   abs(s["test_token_acc_mean"] - 0.716492) < 0.001))
    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
