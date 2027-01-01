"""Verification for PS-ARC K6 w387 beta7 EMA seeds2,3 and combined seeds0-3."""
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
    rows = list(csv.DictReader((HERE / "psarc_next128_full_k6w387_b7_ema_s23_runs.csv").open(encoding="utf-8")))
    summ = json.loads((HERE / "psarc_next128_full_k6w387_b7_ema_s23_summary.json").read_text(encoding="utf-8"))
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
    checks.append(("seeds2,3 full protocol/accounting/finite, raw values",
                   len(rows) == 2 and sorted(by) == [2, 3] and not bad and
                   abs(float(by[2]["test_token_acc"]) - 0.7117919921875) < 1e-12 and
                   abs(float(by[2]["test_bpc"]) - 1.247348718889093) < 1e-9 and
                   abs(float(by[3]["test_token_acc"]) - 0.7158203125) < 1e-12 and
                   abs(float(by[3]["test_bpc"]) - 1.2262535849082372) < 1e-9))
    checks.append(("seeds2,3 EMA.995 exact means: test token0.71673584±0.00077685, "
                   "BPC1.22630944±0.00889426, val0.70690918/1.24405392; "
                   "s2 0.71618652/1.23259863, s3 0.71728516/1.22002025",
                   abs(ema["ema0995_test_token_acc"]["mean"] - 0.71673583984375) < 1e-12 and
                   abs(ema["ema0995_test_token_acc"]["std"] - 0.0007768507117527988) < 1e-12 and
                   abs(ema["ema0995_test_bpc"]["mean"] - 1.226309436274105) < 1e-9 and
                   abs(ema["ema0995_test_bpc"]["std"] - 0.008894258591589056) < 1e-12 and
                   abs(ema["ema0995_val_token_acc"]["mean"] - 0.7069091796875) < 1e-12 and
                   abs(ema["ema0995_val_bpc"]["mean"] - 1.2440539182595263) < 1e-9 and
                   abs(float(by[2]["ema0995_test_token_acc"]) - 0.7161865234375) < 1e-12 and
                   abs(float(by[2]["ema0995_test_bpc"]) - 1.2325986268378444) < 1e-9 and
                   abs(float(by[3]["ema0995_test_token_acc"]) - 0.71728515625) < 1e-12 and
                   abs(float(by[3]["ema0995_test_bpc"]) - 1.2200202457103657) < 1e-9))
    rows01 = list(csv.DictReader((HERE / "psarc_next128_full_k6w387_b7_ema_runs.csv").open(encoding="utf-8")))
    all4 = rows01 + rows
    tok = [float(r["ema0995_test_token_acc"]) for r in all4]
    bpc = [float(r["ema0995_test_bpc"]) for r in all4]
    valtok = [float(r["ema0995_val_token_acc"]) for r in all4]
    valbpc = [float(r["ema0995_val_bpc"]) for r in all4]
    wall = [float(r["wall_seconds"]) for r in all4]
    checks.append(("combined seeds0-3 EMA.995: test token0.71734619±0.00133907, "
                   "BPC1.22498663±0.00536457, val0.70648193/1.24177521, wall380.94s; "
                   "mean beats matched TF1024 mean0.716370/1.226177 (token+0.000976, "
                   "BPC-0.001190) but per-seed mixed: s2 loses both vs TF mean, "
                   "s3 wins both, s0 tie/win, s1 wins both",
                   abs(np.mean(tok) - 0.71734619140625) < 1e-12 and
                   abs(np.std(tok, ddof=1) - 0.0013390692278567981) < 1e-12 and
                   abs(np.mean(bpc) - 1.2249866317149938) < 1e-9 and
                   abs(np.std(bpc, ddof=1) - 0.005364572222840722) < 1e-12 and
                   abs(np.mean(valtok) - 0.70648193359375) < 1e-12 and
                   abs(np.mean(valbpc) - 1.241775212629088) < 1e-9 and
                   abs(np.mean(wall) - 380.9392312500131) < 1e-6 and
                   np.mean(tok) > 0.716370 and np.mean(bpc) < 1.226177 and
                   float(by[2]["ema0995_test_token_acc"]) < 0.716370 and
                   float(by[2]["ema0995_test_bpc"]) > 1.226177 and
                   float(by[3]["ema0995_test_token_acc"]) > 0.716370 and
                   float(by[3]["ema0995_test_bpc"]) < 1.226177))
    checks.append(("seeds2,3 EMA decay comparison .995 selected on mean val BPC: "
                   ".995 1.244054 < .99 1.244974 < .999 1.251867; .995 mean test "
                   "token0.716736/BPC1.226309 beats .99 0.715820/1.226776 and .999 "
                   "0.715210/1.234634; all tau1.0/no BPC change",
                   ema["ema0995_val_bpc"]["mean"] < ema["ema099_val_bpc"]["mean"] <
                   ema["ema0999_val_bpc"]["mean"] and
                   ema["ema0995_test_token_acc"]["mean"] > ema["ema099_test_token_acc"]["mean"] >=
                   ema["ema0999_test_token_acc"]["mean"] and
                   ema["ema0995_test_bpc"]["mean"] < ema["ema099_test_bpc"]["mean"] <
                   ema["ema0999_test_bpc"]["mean"] and
                   all(float(r[k]) == 1.0 for r in rows for k in
                       ("tau_val", "ema099_tau_val", "ema0995_tau_val", "ema0999_tau_val")) and
                   all(abs(float(r[k]) - float(r[k.replace("_bpc_cal", "_bpc")])) < 1e-12
                       for r in rows for k in
                       ("ema099_val_bpc_cal", "ema099_test_bpc_cal",
                        "ema0995_val_bpc_cal", "ema0995_test_bpc_cal",
                        "ema0999_val_bpc_cal", "ema0999_test_bpc_cal"))))
    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
