"""Verification for full-epoch PS-ARC K3 w512 on fresh next128."""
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
    rows = list(csv.DictReader((HERE / "psarc_next128_full_k3w512_runs.csv").open(encoding="utf-8")))
    summ = json.loads((HERE / "psarc_next128_full_k3w512_summary.json").read_text(encoding="utf-8"))
    s = summ["summary"]["psarc_k3_w512"]
    by = {int(r["seed"]): r for r in rows}
    bad = []
    for r in rows:
        if (int(r["width"]) != 512 or int(r["cycle"]) != 3 or
                int(r["params"]) != 1048576 or int(r["mac_per_prediction"]) != 7094272 or
                int(r["batch"]) != 4096 or int(r["updates"]) != 5120 or
                int(r["epoch_windows"]) != 20971520 or r["full_epoch"] != "True" or
                int(r["context"]) != 8 or int(r["horizon"]) != 27 or
                int(r["out_bits"]) != 15 or r["init"] != "orth" or
                abs(float(r["lr_hi"]) - 1e-3) > 1e-12 or
                abs(float(r["lr_lo"]) - 1e-4) > 1e-12):
            bad.append((r["seed"], "protocol"))
        for k in ("val_bpc", "val_token_acc", "test_bpc", "test_token_acc"):
            if not np.isfinite(float(r[k])):
                bad.append((r["seed"], k))
    checks.append(("full k3_w512 seeds0,1 protocol/accounting/finite",
                   len(rows) == 2 and sorted(by) == [0, 1] and not bad and
                   summ["init"] == "orth" and abs(summ["lr_hi"] - 1e-3) < 1e-12))
    checks.append(("full k3_w512 mean values exact: test token0.714294/BPB1.245144, "
                   "val token0.702820/BPB1.266212, wall411.1s, tau1 no calibration change",
                   abs(s["test_token_acc_mean"] - 0.71429443359375) < 1e-12 and
                   abs(s["test_bpc_mean"] - 1.2451435573397303) < 1e-9 and
                   abs(s["val_token_acc_mean"] - 0.70281982421875) < 1e-12 and
                   abs(s["val_bpc_mean"] - 1.2662116900444005) < 1e-9 and
                   abs(s["wall_seconds_mean"] - 411.0955143000174) < 1e-6 and
                   all(float(r["tau_val"]) == 1.0 for r in rows) and
                   all(abs(float(r["test_bpc_cal"]) - float(r["test_bpc"])) < 1e-12 for r in rows)))
    arc0 = (0.712646484375, 1.2664293340890673)
    arc1 = (0.714599609375, 1.2671366987320662)
    m0 = (0.7166748046875, 1.2259412536653547)
    m1 = (0.716064453125, 1.2264122926482366)
    st0 = (0.7127685546875, 1.2519432891514715)
    st1 = (0.7093505859375, 1.2596409208855361)
    checks.append(("full k3_w512 matched-param beats packed ARC1024 on BPC both seeds and mean token "
                   "(0.714294>0.713623) but token splits1/2 (s0 wins,s1 loses), MAC0.356x, wall411s vs724s; "
                   "beats strong TF both metrics both seeds with0.667x params/0.237x MAC/wall~1.01x",
                   s["params"] == 1048576 and
                   abs(s["mac_per_prediction"] / 19922944 - 0.356116) < 0.001 and
                   s["test_bpc_mean"] < 1.266783 and
                   float(by[0]["test_bpc"]) < arc0[1] and float(by[1]["test_bpc"]) < arc1[1] and
                   s["test_token_acc_mean"] > 0.713623 and
                   float(by[0]["test_token_acc"]) > arc0[0] and float(by[1]["test_token_acc"]) < arc1[0] and
                   float(by[0]["test_token_acc"]) > st0[0] and float(by[1]["test_token_acc"]) > st1[0] and
                   float(by[0]["test_bpc"]) < st0[1] and float(by[1]["test_bpc"]) < st1[1] and
                   s["wall_seconds_mean"] > 411 * 0.99 and s["mac_per_prediction"] / 29942784 < 0.24))
    checks.append(("full k3_w512 vs matched TF1024: loses token both seeds (mean -0.00208) and "
                   "BPC both seeds (mean +0.01917); context-majority0.725830 above; wall411s=1.12x matched TF "
                   "despite0.356x MAC -> Python sequential loop still erodes speed",
                   s["test_token_acc_mean"] < 0.716370 and
                   float(by[0]["test_token_acc"]) < m0[0] and float(by[1]["test_token_acc"]) < m1[0] and
                   float(by[0]["test_bpc"]) > m0[1] and float(by[1]["test_bpc"]) > m1[1] and
                   abs(s["test_bpc_mean"] - 1.226177 - 0.01917) < 0.002 and
                   s["test_token_acc_mean"] < 0.725830078125 and
                   s["wall_seconds_mean"] / 366.8 > 1.05))
    checks.append(("full k3_w512 vs orth k1 w724 and orth k1 w1024: same ~params as w724, "
                   "BPC better by0.0133 but token lower by0.0022 (wall0.644x,MAC0.5x); vs w1024 "
                   "half params/quarter MAC, BPC worse+0.0098 but token -0.0018 and wall0.403x",
                   s["test_bpc_mean"] < 1.258395 - 0.01 and
                   s["test_token_acc_mean"] < 0.716492 - 0.001 and
                   s["test_bpc_mean"] > 1.235338 and
                   s["test_token_acc_mean"] < 0.716064 and
                   s["wall_seconds_mean"] / 1019.199 < 0.45))
    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
