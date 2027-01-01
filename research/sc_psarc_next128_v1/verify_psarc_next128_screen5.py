"""Verification for PS-ARC screen5: K6 w387 beta5/7/8/10 refinement."""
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
    for tag, beta in (("scr_k6_b5", 5.0), ("scr_k6_b7", 7.0),
                      ("scr_k6_b8", 8.0), ("scr_k6_b10", 10.0)):
        rows, summ = load(tag)
        if len(rows) != 1 or rows[0]["variant"] != "psarc_k6_w387":
            bad.append((tag, "rows"))
            continue
        r = rows[0]
        data[beta] = r
        if (int(r["seed"]) != 0 or int(r["width"]) != 387 or int(r["cycle"]) != 6 or
                int(r["params"]) != 1048383 or int(r["mac_per_prediction"]) != 4056147 or
                int(r["updates"]) != 400 or int(r["batch"]) != 4096 or
                int(r["horizon"]) != 27 or r["init"] != "orth" or
                abs(float(r["lr_hi"]) - 1e-3) > 1e-12 or
                abs(float(r["lr_lo"]) - 1e-4) > 1e-12 or
                abs(float(r["inject_scale"]) - beta) > 1e-12 or
                abs(summ["inject_scale"] - beta) > 1e-12):
            bad.append((tag, "protocol"))
        for key in ("val_bpc", "val_token_acc", "test_bpc", "test_token_acc"):
            if not np.isfinite(float(r[key])):
                bad.append((tag, key))
        s = summ["summary"]["psarc_k6_w387"]
        if abs(s["val_bpc_mean"] - float(r["val_bpc"])) > 1e-9 or \
           abs(s["test_bpc_mean"] - float(r["test_bpc"])) > 1e-9:
            bad.append((tag, "summary"))
    checks.append(("screen5 K6 w387 beta5/7/8/10 protocol/accounting/summary/finite",
                   not bad))
    b5, b7, b8, b10 = data[5.0], data[7.0], data[8.0], data[10.0]
    checks.append(("K6 w387 beta7 is validation minimum: val0.652466/1.534842, "
                   "test0.661865/1.504729; beats beta5 1.5455,beta8 1.5433,beta10 1.5483 "
                   "and prior beta6 1.5377/beta4 1.5404/beta2 1.5602; also beats K3 beta8 "
                   "val0.652100/1.538212 on both val token+BPC",
                   abs(float(b7["val_bpc"]) - 1.534842485308002) < 1e-9 and
                   abs(float(b7["test_bpc"]) - 1.5047288390898768) < 1e-9 and
                   abs(float(b7["val_token_acc"]) - 0.6524658203125) < 1e-12 and
                   abs(float(b5["val_bpc"]) - 1.5454911351014746) < 1e-9 and
                   abs(float(b8["val_bpc"]) - 1.5432952606152581) < 1e-9 and
                   abs(float(b10["val_bpc"]) - 1.5482789738719607) < 1e-9 and
                   float(b7["val_bpc"]) < float(b5["val_bpc"]) and
                   float(b7["val_bpc"]) < float(b8["val_bpc"]) and
                   float(b7["val_bpc"]) < float(b10["val_bpc"]) and
                   float(b7["val_token_acc"]) > float(b5["val_token_acc"]) and
                   float(b7["val_token_acc"]) > float(b8["val_token_acc"]) and
                   float(b7["val_token_acc"]) > float(b10["val_token_acc"]) and
                   float(b7["val_bpc"]) < 1.538212313369008 and
                   float(b7["val_token_acc"]) > 0.652099609375))
    checks.append(("all4 screen5 runs temperature tau=1.0/no calibration BPC change",
                   all(float(r["tau_val"]) == 1.0 and
                       abs(float(r["test_bpc_cal"]) - float(r["test_bpc"])) < 1e-12
                       for r in data.values())))
    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
