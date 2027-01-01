"""Verification for PS-ARC periodic-K validation screen on fresh next128."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
SPECS = {
    "psarc_k1_w724": (724, 1),
    "psarc_k2_w591": (591, 2),
    "psarc_k2_w724": (724, 2),
    "psarc_k3_w512": (512, 3),
    "psarc_k3_w724": (724, 3),
}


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
    data = {}
    bad = []
    for tag, lr in (("scr_lr10", 1e-3), ("scr_lr6", 6e-4)):
        rows, summ = load(tag)
        if len(rows) != 5 or sorted(r["variant"] for r in rows) != sorted(SPECS):
            bad.append((tag, "rows"))
        if abs(summ["lr_hi"] - lr) > 1e-12 or summ["init"] != "orth":
            bad.append((tag, "meta"))
        by = {r["variant"]: r for r in rows}
        for v, (w, k) in SPECS.items():
            r = by.get(v)
            if r is None:
                bad.append((tag, v, "missing"))
                continue
            params = (1 + k) * w * w
            mac = 27 * w * w + 8 * w * 4
            if (int(r["seed"]) != 0 or int(r["width"]) != w or int(r["cycle"]) != k or
                    int(r["params"]) != params or int(r["mac_per_prediction"]) != mac or
                    int(r["updates"]) != 400 or int(r["batch"]) != 4096 or
                    int(r["horizon"]) != 27 or r["init"] != "orth" or
                    abs(float(r["lr_hi"]) - lr) > 1e-12 or
                    abs(float(r["lr_lo"]) - lr / 10) > 1e-12 or r["full_epoch"] != "False"):
                bad.append((tag, v, "protocol"))
            for key in ("val_bpc", "val_token_acc", "test_bpc", "test_token_acc"):
                if not np.isfinite(float(r[key])):
                    bad.append((tag, v, key))
            s = summ["summary"][v]
            if (abs(s["val_bpc_mean"] - float(r["val_bpc"])) > 1e-9 or
                    abs(s["test_bpc_mean"] - float(r["test_bpc"])) > 1e-9 or
                    abs(s["val_token_acc_mean"] - float(r["val_token_acc"])) > 1e-12):
                bad.append((tag, v, "summary"))
        data[tag] = (rows, summ, by)
    checks.append(("screen lr1e-3/lr6e-4: 5 variants x seed0 x400 updates protocol/accounting/summary/finite",
                   len(data) == 2 and not bad))
    d10 = data["scr_lr10"][2]
    d6 = data["scr_lr6"][2]
    k1 = d10["psarc_k1_w724"]
    checks.append(("K1 w724 reproduces prior orth sweep exactly at 400 updates "
                   "(lr10 val0.629272/1.651702 test0.640625/1.610055; lr6 val0.630493/1.676195)",
                   abs(float(k1["val_bpc"]) - 1.6517019448468666) < 1e-12 and
                   abs(float(k1["test_bpc"]) - 1.6100549700792306) < 1e-12 and
                   abs(float(d6["psarc_k1_w724"]["val_bpc"]) - 1.6761950260521443) < 1e-12))
    k3 = d10["psarc_k3_w512"]
    k2p = d10["psarc_k2_w724"]
    k3p = d10["psarc_k3_w724"]
    checks.append(("periodic-K positive screen at lr1e-3: k3_w512 (matched params1,048,576, MAC7,094,272=0.356x packed) "
                   "val0.642822/1.610439 test0.651855/1.568849 beats k1_w724 val0.629272/1.651702 "
                   "test0.640625/1.610055 on token and BPC; k2_w724 val0.639404/1.600490 test0.652710/1.566809; "
                   "k3_w724 val0.639526/1.595535 test0.651367/1.556004; all beat k1 on val token+BPC",
                   abs(float(k3["val_token_acc"]) - 0.642822265625) < 1e-12 and
                   abs(float(k3["val_bpc"]) - 1.6104391793212582) < 1e-9 and
                   abs(float(k3["test_token_acc"]) - 0.65185546875) < 1e-12 and
                   abs(float(k3["test_bpc"]) - 1.568848958828407) < 1e-9 and
                   float(k3["val_token_acc"]) > float(k1["val_token_acc"]) and
                   float(k3["val_bpc"]) < float(k1["val_bpc"]) and
                   float(k2p["val_token_acc"]) > float(k1["val_token_acc"]) and
                   float(k2p["val_bpc"]) < float(k1["val_bpc"]) and
                   float(k3p["val_token_acc"]) > float(k1["val_token_acc"]) and
                   float(k3p["val_bpc"]) < float(k1["val_bpc"]) and
                   int(k3["params"]) == 1048576 and int(k3["mac_per_prediction"]) == 7094272))
    k2s10 = d10["psarc_k2_w591"]
    k2s6 = d6["psarc_k2_w591"]
    checks.append(("k2_w591 matched params1,047,843/MAC9,449,499 collapses at lr1e-3 "
                   "(val0.332641/3.154723) but lower lr6e-4 recovers val0.633057/1.652087 "
                   "test0.649902/1.620803 -> width-dependent stability persists at N=591",
                   abs(float(k2s10["val_bpc"]) - 3.154723168196327) < 1e-9 and
                   abs(float(k2s6["val_bpc"]) - 1.6520873579674502) < 1e-9 and
                   abs(float(k2s6["test_bpc"]) - 1.620803025844902) < 1e-9 and
                   float(k2s6["val_token_acc"]) > 0.63))
    taus = [float(r["tau_val"]) for tag in data for r in data[tag][0]]
    cal_eq = all(abs(float(r["test_bpc_cal"]) - float(r["test_bpc"])) < 1e-12
                 for tag in data for r in data[tag][0])
    checks.append(("post-hoc fixed-decoder temperature calibration selects tau=1.0 for all10 "
                   "screened models and changes no test BPC -> no calibration gain at400 updates",
                   all(t == 1.0 for t in taus) and cal_eq and len(taus) == 10))
    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
