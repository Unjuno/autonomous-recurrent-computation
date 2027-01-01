"""Verification for derived PS-ARC hybrid learned-head full-epoch run (seeds0,1)."""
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
    rows = list(csv.DictReader((HERE / "psarc_hybrid_next128_full_p16_b7_lr15_runs.csv").open(encoding="utf-8")))
    summ = json.loads((HERE / "psarc_hybrid_next128_full_p16_b7_lr15_summary.json").read_text(encoding="utf-8"))
    s = summ["summary"]["psarc_head_k6_w387_p16"]
    ema = s["ema"]
    by = {int(r["seed"]): r for r in rows}
    bad = []
    for r in rows:
        if (r["variant"] != "psarc_head_k6_w387_p16" or int(r["width"]) != 387 or
                int(r["cycle"]) != 6 or int(r["prep"]) != 16 or
                r["learn_head"] != "True" or r["learn_embed"] != "False" or
                r["tied"] != "False" or r["tied_div_beta"] != "False" or
                int(r["params"]) != 1054591 or int(r["mac_per_prediction"]) != 3600648 or
                int(r["batch"]) != 4096 or int(r["updates"]) != 5120 or
                int(r["epoch_windows"]) != 20971520 or r["full_epoch"] != "True" or
                int(r["context"]) != 8 or int(r["vocab"]) != 16 or int(r["out_bits"]) != 15 or
                r["init"] != "orth" or abs(float(r["lr_hi"]) - 1.5e-3) > 1e-12 or
                abs(float(r["lr_lo"]) - 1.5e-4) > 1e-12 or
                abs(float(r["inject_scale"]) - 7.0) > 1e-12 or
                r["ema_decays"] != "0.99;0.995;0.999"):
            bad.append((r["seed"], "protocol"))
        for k in ("val_bpc", "val_token_acc", "test_bpc", "test_token_acc",
                  "ema099_val_bpc", "ema099_val_token_acc", "ema099_test_bpc",
                  "ema099_test_token_acc", "ema0995_val_bpc", "ema0995_val_token_acc",
                  "ema0995_test_bpc", "ema0995_test_token_acc", "ema0999_val_bpc",
                  "ema0999_val_token_acc", "ema0999_test_bpc", "ema0999_test_token_acc",
                  "wall_seconds", "final_train_loss"):
            if not np.isfinite(float(r[k])):
                bad.append((r["seed"], k))
    # parameter/MAC formulas for learned-head fixed-4bit-input untied model
    n, k = 387, 6
    exp_params = (1 + k) * n * n + 16 * n + 16
    exp_mac = (8 + 16) * n * n + 16 * n
    checks.append(("full learned-head p16 seeds0,1 protocol/accounting/finite "
                   f"(params={exp_params}, MAC={exp_mac}=0.181x packed ARC1024)",
                   len(rows) == 2 and sorted(by) == [0, 1] and not bad and
                   exp_params == 1054591 and exp_mac == 3600648))
    checks.append(("raw summary exact means: val0.70635986/1.24885219, "
                   "test0.71612549/1.23752993, wall343.37s",
                   abs(s["val_token_acc_mean"] - 0.70635986328125) < 1e-12 and
                   abs(s["val_bpc_mean"] - 1.2488521912229358) < 1e-9 and
                   abs(s["test_token_acc_mean"] - 0.71612548828125) < 1e-12 and
                   abs(s["test_bpc_mean"] - 1.2375299283816963) < 1e-9 and
                   abs(s["wall_seconds_mean"] - 343.37339709998923) < 1e-6))
    checks.append(("EMA summary exact means: .99 val0.70776367/1.23971458 test0.718750/1.22681416; "
                   ".995 val0.70758057/1.23959871 test0.71868896/1.22632788; "
                   ".999 val0.70574951/1.25122168 test0.71508789/1.23794613; tau1 everywhere and "
                   "calibration BPC equals raw BPC",
                   abs(ema["ema099_val_token_acc"]["mean"] - 0.707763671875) < 1e-12 and
                   abs(ema["ema099_val_bpc"]["mean"] - 1.239714580999944) < 1e-9 and
                   abs(ema["ema099_test_token_acc"]["mean"] - 0.71875) < 1e-12 and
                   abs(ema["ema099_test_bpc"]["mean"] - 1.2268141623587248) < 1e-9 and
                   abs(ema["ema0995_val_token_acc"]["mean"] - 0.70758056640625) < 1e-12 and
                   abs(ema["ema0995_val_bpc"]["mean"] - 1.2395987076889252) < 1e-9 and
                   abs(ema["ema0995_test_token_acc"]["mean"] - 0.71868896484375) < 1e-12 and
                   abs(ema["ema0995_test_bpc"]["mean"] - 1.2263278814134102) < 1e-9 and
                   abs(ema["ema0999_val_token_acc"]["mean"] - 0.70574951171875) < 1e-12 and
                   abs(ema["ema0999_val_bpc"]["mean"] - 1.2512216821951982) < 1e-9 and
                   abs(ema["ema0999_test_token_acc"]["mean"] - 0.715087890625) < 1e-12 and
                   abs(ema["ema0999_test_bpc"]["mean"] - 1.2379461263967844) < 1e-9 and
                   all(abs(float(r[k]) - 1.0) < 1e-12 for r in rows for k in
                       ("tau_val", "ema099_tau_val", "ema0995_tau_val", "ema0999_tau_val")) and
                   all(abs(float(r[a]) - float(r[b])) < 1e-12 for r in rows for a, b in (
                       ("val_bpc_cal", "val_bpc"), ("test_bpc_cal", "test_bpc"),
                       ("ema099_val_bpc_cal", "ema099_val_bpc"),
                       ("ema099_test_bpc_cal", "ema099_test_bpc"),
                       ("ema0995_val_bpc_cal", "ema0995_val_bpc"),
                       ("ema0995_test_bpc_cal", "ema0995_test_bpc"),
                       ("ema0999_val_bpc_cal", "ema0999_val_bpc"),
                       ("ema0999_test_bpc_cal", "ema0999_test_bpc")))))
    checks.append(("validation selects EMA .995 by lowest val BPC among raw/.99/.995/.999 "
                   "(1.239599 < 1.239715 < 1.248852 < 1.251222); .995 vs .99 is close and mixed: "
                   ".99 has higher val/test token and worse test BPC",
                   ema["ema0995_val_bpc"]["mean"] < ema["ema099_val_bpc"]["mean"] <
                   s["val_bpc_mean"] < ema["ema0999_val_bpc"]["mean"] and
                   ema["ema099_val_token_acc"]["mean"] > ema["ema0995_val_token_acc"]["mean"] and
                   ema["ema099_test_token_acc"]["mean"] > ema["ema0995_test_token_acc"]["mean"] and
                   ema["ema099_test_bpc"]["mean"] > ema["ema0995_test_bpc"]["mean"]))
    mtf_tok0, mtf_tok1 = 0.7166748046875, 0.716064453125
    mtf_bpc0, mtf_bpc1 = 1.2259412536653547, 1.2264122926482366
    mtf_vtok = 0.7022705078125
    mtf_vbpc = 1.2492476008351008
    checks.append(("vs matched TF1024 seeds0,1: hybrid EMA.995 mean token0.718689 >0.716370 "
                   "(wins both seeds) but mean BPC1.226328 >1.226177 (loses: seed0 worse +0.001393, "
                   "seed1 better -0.001091); validation wins both metrics; context8-majority "
                   "0.725830 still above",
                   abs(float(by[0]["ema0995_test_token_acc"]) - 0.7183837890625) < 1e-12 and
                   abs(float(by[1]["ema0995_test_token_acc"]) - 0.718994140625) < 1e-12 and
                   abs(float(by[0]["ema0995_test_bpc"]) - 1.22733449586891) < 1e-9 and
                   abs(float(by[1]["ema0995_test_bpc"]) - 1.22532126695791) < 1e-9 and
                   float(by[0]["ema0995_test_token_acc"]) > mtf_tok0 and
                   float(by[1]["ema0995_test_token_acc"]) > mtf_tok1 and
                   float(by[0]["ema0995_test_bpc"]) > mtf_bpc0 and
                   float(by[1]["ema0995_test_bpc"]) < mtf_bpc1 and
                   ema["ema0995_test_token_acc"]["mean"] - 0.71636962890625 > 0.0023 and
                   ema["ema0995_test_bpc"]["mean"] - 1.2261767731567956 > 0.0 and
                   ema["ema0995_test_bpc"]["mean"] - 1.2261767731567956 < 0.0002 and
                   ema["ema0995_val_token_acc"]["mean"] > mtf_vtok and
                   ema["ema0995_val_bpc"]["mean"] < mtf_vbpc and
                   ema["ema0995_test_token_acc"]["mean"] < 0.725830078125))
    checks.append(("vs fixed-decoder PS-ARC K6 w387 beta7 EMA.995 seeds0,1: hybrid token higher "
                   "0.718689>0.717957 and val token0.707581>0.706055, but test BPC worse "
                   "1.226328>1.223664 and val BPC slightly worse1.239599>1.239497 (mixed tradeoff); "
                   "hybrid MAC0.181x vs0.204x packed, params+6208, wall343.4s vs386.7s",
                   ema["ema0995_test_token_acc"]["mean"] > 0.71795654296875 and
                   ema["ema0995_test_bpc"]["mean"] > 1.2236638271558824 and
                   ema["ema0995_val_token_acc"]["mean"] > 0.7060546875 and
                   ema["ema0995_val_bpc"]["mean"] > 1.2394965069986499 and
                   exp_mac < 4056147 and exp_params - 1048383 == 6208 and
                   s["wall_seconds_mean"] < 386.68627675))
    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
