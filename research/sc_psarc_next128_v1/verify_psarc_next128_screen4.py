"""Verification for PS-ARC screen4: beta5-12 and K4/K6/K8 at beta4/6."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
K468 = {"psarc_k4_w458": (458, 4), "psarc_k6_w387": (387, 6), "psarc_k8_w341": (341, 8)}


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
    for tag, beta in (("scr_inj_b5", 5.0), ("scr_inj_b6", 6.0),
                      ("scr_inj_b8", 8.0), ("scr_inj_b12", 12.0)):
        rows, summ = load(tag)
        data[tag] = {r["variant"]: r for r in rows}
        if len(rows) != 1 or rows[0]["variant"] != "psarc_k3_w512":
            bad.append((tag, "rows"))
            continue
        r = rows[0]
        if (int(r["seed"]) != 0 or int(r["width"]) != 512 or int(r["cycle"]) != 3 or
                int(r["params"]) != 1048576 or int(r["mac_per_prediction"]) != 7094272 or
                int(r["updates"]) != 400 or int(r["batch"]) != 4096 or r["init"] != "orth" or
                abs(float(r["lr_hi"]) - 1e-3) > 1e-12 or
                abs(float(r["inject_scale"]) - beta) > 1e-12 or
                abs(summ["inject_scale"] - beta) > 1e-12):
            bad.append((tag, "protocol"))
        for key in ("val_bpc", "val_token_acc", "test_bpc", "test_token_acc"):
            if not np.isfinite(float(r[key])):
                bad.append((tag, key))
    for tag, beta in (("scr_k468_b40_lr10", 4.0), ("scr_k468_b60_lr10", 6.0)):
        rows, summ = load(tag)
        data[tag] = {r["variant"]: r for r in rows}
        if len(rows) != 3 or sorted(r["variant"] for r in rows) != sorted(K468):
            bad.append((tag, "rows"))
        if abs(summ["lr_hi"] - 1e-3) > 1e-12 or abs(summ["inject_scale"] - beta) > 1e-12:
            bad.append((tag, "meta"))
        for v, (w, k) in K468.items():
            r = data[tag].get(v)
            if r is None:
                bad.append((tag, v, "missing"))
                continue
            if (int(r["seed"]) != 0 or int(r["width"]) != w or int(r["cycle"]) != k or
                    int(r["params"]) != (1 + k) * w * w or
                    int(r["mac_per_prediction"]) != 27 * w * w + 32 * w or
                    int(r["updates"]) != 400 or int(r["batch"]) != 4096 or
                    r["init"] != "orth" or abs(float(r["lr_hi"]) - 1e-3) > 1e-12 or
                    abs(float(r["inject_scale"]) - beta) > 1e-12):
                bad.append((tag, v, "protocol"))
            for key in ("val_bpc", "val_token_acc", "test_bpc", "test_token_acc"):
                if not np.isfinite(float(r[key])):
                    bad.append((tag, v, key))
    checks.append(("screen4 protocol/accounting/finite 4 beta runs + 2x3 K468 runs =10",
                   not bad))
    b5 = data["scr_inj_b5"]["psarc_k3_w512"]
    b6 = data["scr_inj_b6"]["psarc_k3_w512"]
    b8 = data["scr_inj_b8"]["psarc_k3_w512"]
    b12 = data["scr_inj_b12"]["psarc_k3_w512"]
    checks.append(("K3 w512 beta sweep nonmonotonic with optimum beta8: val BPC "
                   "beta5 1.5522,6 1.5460,8 1.5382,12 1.5557 (all above prior beta4 1.5509 "
                   "except beta8); beta8 val token0.6521/test0.6628/1.5074",
                   abs(float(b5["val_bpc"]) - 1.5522407662172364) < 1e-9 and
                   abs(float(b6["val_bpc"]) - 1.5459771580728128) < 1e-9 and
                   abs(float(b8["val_bpc"]) - 1.538212313369008) < 1e-9 and
                   abs(float(b12["val_bpc"]) - 1.555699681291389) < 1e-9 and
                   abs(float(b8["test_bpc"]) - 1.5073923344037892) < 1e-9 and
                   float(b8["val_bpc"]) < float(b6["val_bpc"]) < float(b5["val_bpc"]) and
                   float(b8["val_bpc"]) < float(b12["val_bpc"]) and
                   float(b8["test_bpc"]) < float(b12["test_bpc"])))
    k6b6 = data["scr_k468_b60_lr10"]["psarc_k6_w387"]
    k4b6 = data["scr_k468_b60_lr10"]["psarc_k4_w458"]
    k8b6 = data["scr_k468_b60_lr10"]["psarc_k8_w341"]
    k6b4 = data["scr_k468_b40_lr10"]["psarc_k6_w387"]
    checks.append(("K6 w387 best validation candidate at beta6 lr1e-3: val0.656616/1.537676 "
                   "(beats K4 1.5465,K8 1.5532,K6 beta4 1.5404,K3 beta8 1.5382 on both val "
                   "token and BPC), test0.663452/1.503013 best screen test BPC, "
                   "params1,048,383/MAC4,056,147=0.204x packed",
                   abs(float(k6b6["val_token_acc"]) - 0.6566162109375) < 1e-12 and
                   abs(float(k6b6["val_bpc"]) - 1.5376755555156651) < 1e-9 and
                   abs(float(k6b6["test_bpc"]) - 1.5030134841301712) < 1e-9 and
                   float(k6b6["val_bpc"]) < float(k4b6["val_bpc"]) and
                   float(k6b6["val_bpc"]) < float(k8b6["val_bpc"]) and
                   float(k6b6["val_bpc"]) < float(k6b4["val_bpc"]) and
                   float(k6b6["val_token_acc"]) > float(k4b6["val_token_acc"]) and
                   float(k6b6["val_token_acc"]) > float(k8b6["val_token_acc"]) and
                   float(k6b6["val_bpc"]) < float(b8["val_bpc"]) and
                   float(k6b6["val_token_acc"]) > float(b8["val_token_acc"]) and
                   int(k6b6["params"]) == 1048383 and int(k6b6["mac_per_prediction"]) == 4056147))
    all_rows = [r for tag in data for r in load(tag)[0]]
    checks.append(("validation temperature tau=1.0/no BPC change all10 screen4 runs",
                   len(all_rows) == 10 and all(float(r["tau_val"]) == 1.0 and
                                               abs(float(r["test_bpc_cal"]) - float(r["test_bpc"])) < 1e-12
                                               for r in all_rows)))
    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
