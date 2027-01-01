"""Verification for PS-ARC screen3: higher beta, K4/K6/K8 with beta2."""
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
    rows_by_tag = {}
    for tag, beta in (("scr_inj_b25", 2.5), ("scr_inj_b30", 3.0),
                      ("scr_inj_b40", 4.0), ("scr_inj_b20_lr6", 2.0)):
        rows, summ = load(tag)
        rows_by_tag[tag] = {r["variant"]: r for r in rows}
        lr = 6e-4 if tag == "scr_inj_b20_lr6" else 1e-3
        if len(rows) != 1 or rows[0]["variant"] != "psarc_k3_w512":
            bad.append((tag, "rows"))
            continue
        r = rows[0]
        if (int(r["seed"]) != 0 or int(r["width"]) != 512 or int(r["cycle"]) != 3 or
                int(r["params"]) != 1048576 or int(r["mac_per_prediction"]) != 7094272 or
                int(r["updates"]) != 400 or int(r["batch"]) != 4096 or
                int(r["horizon"]) != 27 or r["init"] != "orth" or
                abs(float(r["lr_hi"]) - lr) > 1e-12 or
                abs(float(r["lr_lo"]) - lr / 10) > 1e-12 or
                abs(float(r["inject_scale"]) - beta) > 1e-12 or
                abs(summ["inject_scale"] - beta) > 1e-12):
            bad.append((tag, "protocol"))
        for key in ("val_bpc", "val_token_acc", "test_bpc", "test_token_acc"):
            if not np.isfinite(float(r[key])):
                bad.append((tag, key))
        s = summ["summary"]["psarc_k3_w512"]
        if abs(s["val_bpc_mean"] - float(r["val_bpc"])) > 1e-9:
            bad.append((tag, "summary"))
    for tag, beta in (("scr_k468_b20_lr10", 2.0), ("scr_k468_b40_lr10", 4.0),
                      ("scr_k468_b60_lr10", 6.0)):
        if tag not in ("scr_k468_b20_lr10",):
            # tags k468_b40/b60 may be loaded later; screen3 file covers b20 only
            continue
        rows, summ = load(tag)
        rows_by_tag[tag] = {r["variant"]: r for r in rows}
        if len(rows) != 3 or sorted(r["variant"] for r in rows) != sorted(K468):
            bad.append((tag, "rows"))
        if abs(summ["lr_hi"] - 1e-3) > 1e-12 or abs(summ["inject_scale"] - beta) > 1e-12:
            bad.append((tag, "meta"))
        for v, (w, k) in K468.items():
            r = rows_by_tag[tag].get(v)
            if r is None:
                bad.append((tag, v, "missing"))
                continue
            params = (1 + k) * w * w
            mac = 27 * w * w + 32 * w
            if (int(r["seed"]) != 0 or int(r["width"]) != w or int(r["cycle"]) != k or
                    int(r["params"]) != params or int(r["mac_per_prediction"]) != mac or
                    int(r["updates"]) != 400 or int(r["batch"]) != 4096 or
                    r["init"] != "orth" or abs(float(r["lr_hi"]) - 1e-3) > 1e-12 or
                    abs(float(r["inject_scale"]) - beta) > 1e-12):
                bad.append((tag, v, "protocol"))
            for key in ("val_bpc", "val_token_acc", "test_bpc", "test_token_acc"):
                if not np.isfinite(float(r[key])):
                    bad.append((tag, v, key))
    for tag, beta in (("scr_k68_b20_lr6", 2.0),):
        rows, summ = load(tag)
        rows_by_tag[tag] = {r["variant"]: r for r in rows}
        if len(rows) != 2 or sorted(r["variant"] for r in rows) != ["psarc_k6_w387", "psarc_k8_w341"]:
            bad.append((tag, "rows"))
        if abs(summ["lr_hi"] - 6e-4) > 1e-12 or abs(summ["inject_scale"] - beta) > 1e-12:
            bad.append((tag, "meta"))
    checks.append(("screen3 protocol/accounting/summary/finite for beta sweep and K4/K6/K8 beta2",
                   not bad))
    b25 = rows_by_tag["scr_inj_b25"]["psarc_k3_w512"]
    b30 = rows_by_tag["scr_inj_b30"]["psarc_k3_w512"]
    b40 = rows_by_tag["scr_inj_b40"]["psarc_k3_w512"]
    b20lr6 = rows_by_tag["scr_inj_b20_lr6"]["psarc_k3_w512"]
    checks.append(("higher injection beta monotonically lowers K3 w512 val BPC: beta2 1.5747 -> "
                   "2.5 1.5674 ->3.0 1.5586 ->4.0 1.5509; test also improves1.5384->1.5102; "
                   "beta4 selected; lr1e-3 clearly beats lr6e-4 at beta2 val1.5747 vs1.6056",
                   abs(float(b25["val_bpc"]) - 1.5673666403606203) < 1e-9 and
                   abs(float(b30["val_bpc"]) - 1.5585848622422636) < 1e-9 and
                   abs(float(b40["val_bpc"]) - 1.5508893265467563) < 1e-9 and
                   abs(float(b40["test_bpc"]) - 1.5102341757266462) < 1e-9 and
                   float(b25["val_bpc"]) < 1.5747 and
                   float(b30["val_bpc"]) < float(b25["val_bpc"]) and
                   float(b40["val_bpc"]) < float(b30["val_bpc"]) and
                   float(b20lr6["val_bpc"]) > 1.60))
    k468 = rows_by_tag["scr_k468_b20_lr10"]
    k4 = k468["psarc_k4_w458"]
    k6 = k468["psarc_k6_w387"]
    k8 = k468["psarc_k8_w341"]
    checks.append(("K4/K6/K8 with beta2 lr1e-3 all beat K3 beta2 val BPC1.5747: "
                   "K4 w458 1.5552, K6 w387 1.5602, K8 w341 1.5701; K4 best val BPC; "
                   "K8 uses1,046,529 params and MAC3,150,499=0.158x packed; lr1e-3 beats6e-4 for K6/K8",
                   abs(float(k4["val_bpc"]) - 1.5552391117523785) < 1e-9 and
                   abs(float(k6["val_bpc"]) - 1.5601569556538006) < 1e-9 and
                   abs(float(k8["val_bpc"]) - 1.5701223183753952) < 1e-9 and
                   float(k4["val_bpc"]) < float(k6["val_bpc"]) < float(k8["val_bpc"]) < 1.5747 and
                   int(k8["params"]) == 1046529 and int(k8["mac_per_prediction"]) == 3150499 and
                   float(rows_by_tag["scr_k68_b20_lr6"]["psarc_k6_w387"]["val_bpc"]) > 1.59 and
                   float(rows_by_tag["scr_k68_b20_lr6"]["psarc_k8_w341"]["val_bpc"]) > 1.61))
    all_rows = [r for tag in ("scr_inj_b25", "scr_inj_b30", "scr_inj_b40",
                              "scr_inj_b20_lr6", "scr_k468_b20_lr10", "scr_k68_b20_lr6")
                for r in load(tag)[0]]
    checks.append(("validation temperature calibration tau=1.0/no BPC change all9 screen3 runs",
                   len(all_rows) == 9 and all(float(r["tau_val"]) == 1.0 and
                                               abs(float(r["test_bpc_cal"]) - float(r["test_bpc"])) < 1e-12
                                               for r in all_rows)))
    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
