"""Verification for PS-ARC K4/K6 and injection-scale validation screens."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
K46 = {"psarc_k4_w458": (458, 4), "psarc_k4_w512": (512, 4), "psarc_k6_w387": (387, 6)}


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load(tag):
    rows = list(csv.DictReader((HERE / f"psarc_next128_{tag}_runs.csv").open(encoding="utf-8")))
    summ = json.loads((HERE / f"psarc_next128_{tag}_summary.json").read_text(encoding="utf-8"))
    return rows, summ


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    bad = []
    data = {}
    for tag, lr in (("scr_k46_lr10", 1e-3), ("scr_k46_lr6", 6e-4)):
        rows, summ = load(tag)
        if len(rows) != 3 or sorted(r["variant"] for r in rows) != sorted(K46):
            bad.append((tag, "rows"))
        if abs(summ["lr_hi"] - lr) > 1e-12 or summ.get("inject_scale") != 1.0:
            bad.append((tag, "meta"))
        by = {r["variant"]: r for r in rows}
        for v, (w, k) in K46.items():
            r = by.get(v)
            if r is None:
                bad.append((tag, v, "missing"))
                continue
            params = (1 + k) * w * w
            mac = 27 * w * w + 32 * w
            if (int(r["seed"]) != 0 or int(r["width"]) != w or int(r["cycle"]) != k or
                    int(r["params"]) != params or int(r["mac_per_prediction"]) != mac or
                    int(r["updates"]) != 400 or int(r["batch"]) != 4096 or
                    int(r["horizon"]) != 27 or r["init"] != "orth" or
                    abs(float(r["lr_hi"]) - lr) > 1e-12 or
                    abs(float(r["lr_lo"]) - lr / 10) > 1e-12 or
                    abs(float(r["inject_scale"]) - 1.0) > 1e-12):
                bad.append((tag, v, "protocol"))
            for key in ("val_bpc", "val_token_acc", "test_bpc", "test_token_acc"):
                if not np.isfinite(float(r[key])):
                    bad.append((tag, v, key))
            s = summ["summary"][v]
            if abs(s["val_bpc_mean"] - float(r["val_bpc"])) > 1e-9 or \
               abs(s["test_bpc_mean"] - float(r["test_bpc"])) > 1e-9:
                bad.append((tag, v, "summary"))
        data[tag] = by
    for tag, b in (("scr_inj_b05", 0.5), ("scr_inj_b20", 2.0)):
        rows, summ = load(tag)
        if len(rows) != 1 or rows[0]["variant"] != "psarc_k3_w512":
            bad.append((tag, "rows"))
        r = rows[0]
        if (int(r["seed"]) != 0 or int(r["width"]) != 512 or int(r["cycle"]) != 3 or
                int(r["params"]) != 1048576 or int(r["mac_per_prediction"]) != 7094272 or
                int(r["updates"]) != 400 or int(r["batch"]) != 4096 or
                r["init"] != "orth" or abs(float(r["lr_hi"]) - 1e-3) > 1e-12 or
                abs(float(r["inject_scale"]) - b) > 1e-12 or
                abs(summ.get("inject_scale", -1) - b) > 1e-12):
            bad.append((tag, "protocol"))
        for key in ("val_bpc", "val_token_acc", "test_bpc", "test_token_acc"):
            if not np.isfinite(float(r[key])):
                bad.append((tag, key))
        data[tag] = {r["variant"]: r}
    checks.append(("K4/K6 screen protocol/accounting/summary/finite exact "
                   "(new inject_scale column=1.0 for K46 runs)",
                   not bad))
    k4m = data["scr_k46_lr10"]["psarc_k4_w458"]
    k6m = data["scr_k46_lr10"]["psarc_k6_w387"]
    k4w = data["scr_k46_lr10"]["psarc_k4_w512"]
    checks.append(("K4/K6 matched-param lr1e-3 beats K3 w512 val BPC: K4 w458 "
                   "val0.6414/1.6052 params1,048,820 MAC5,678,284(0.285x packed); "
                   "K6 w387 val0.6461/1.5932 params1,048,383 MAC4,056,147(0.204x); "
                   "K3 w512 ref val0.6428/1.6104; K6 beats K3 on val token+BPC with fewer params/MAC",
                   abs(float(k4m["val_bpc"]) - 1.6052) < 3e-4 and
                   abs(float(k6m["val_bpc"]) - 1.5932) < 3e-4 and
                   float(k4m["val_bpc"]) < 1.610439 and
                   float(k6m["val_bpc"]) < 1.610439 and
                   float(k6m["val_token_acc"]) > 0.642822 and
                   int(k6m["params"]) == 1048383 and int(k6m["mac_per_prediction"]) == 4056147 and
                   abs(int(k4m["mac_per_prediction"]) / 19922944 - 0.285) < 0.002 and
                   abs(int(k6m["mac_per_prediction"]) / 19922944 - 0.204) < 0.002))
    b1 = data["scr_inj_b20"]["psarc_k3_w512"]
    b05 = data["scr_inj_b05"]["psarc_k3_w512"]
    checks.append(("injection scale direction on K3 w512 lr1e-3: beta2.0 raises val0.6428/1.6104 "
                   "to0.6537/1.5747 and test0.6519/1.5688 to0.6558/1.5384; beta0.5 worsens "
                   "val0.6295/1.6565; no change to params/MAC",
                   abs(float(b1["val_bpc"]) - 1.5747) < 3e-4 and
                   abs(float(b1["test_bpc"]) - 1.5384) < 3e-4 and
                   abs(float(b05["val_bpc"]) - 1.6565) < 3e-4 and
                   float(b1["val_bpc"]) < 1.610439 and
                   float(b1["val_token_acc"]) > 0.642822 and
                   float(b1["test_bpc"]) < 1.568849 and
                   float(b05["val_bpc"]) > 1.610439 and
                   int(b1["params"]) == 1048576 and int(b1["mac_per_prediction"]) == 7094272))
    all_rows = [r for tag in ("scr_k46_lr10", "scr_k46_lr6") for r in load(tag)[0]] + \
               [load("scr_inj_b05")[0][0], load("scr_inj_b20")[0][0]]
    taus_ok = all(float(r["tau_val"]) == 1.0 and
                  abs(float(r["test_bpc_cal"]) - float(r["test_bpc"])) < 1e-12 for r in all_rows)
    checks.append(("validation temperature calibration still tau=1.0/no BPC change for all8 new runs",
                   taus_ok and len(all_rows) == 8))
    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
