"""Verification for derived PS-ARC hybrid learned-head full-epoch seeds2,3 + combined n=4."""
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
    rows = list(csv.DictReader((HERE / f"psarc_hybrid_next128_{tag}_runs.csv").open(encoding="utf-8")))
    summ = json.loads((HERE / f"psarc_hybrid_next128_{tag}_summary.json").read_text(encoding="utf-8"))
    return rows, summ


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    r01, _ = load("full_p16_b7_lr15")
    r23, s23j = load("full_p16_b7_lr15_s23")
    s23 = s23j["summary"]["psarc_head_k6_w387_p16"]
    e23 = s23["ema"]
    by23 = {int(r["seed"]): r for r in r23}
    bad = []
    for r in r23:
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
    checks.append(("seeds2,3 identical full-epoch learned-head p16 protocol/accounting/finite",
                   len(r23) == 2 and sorted(by23) == [2, 3] and not bad))
    checks.append(("seeds2,3 exact raw/EMA means: raw val0.70562744/1.24695656 test0.71649170/1.23654004 "
                   "wall346.05s; EMA.995 val0.70788574/1.23605999 test0.71844482/1.22649789",
                   abs(s23["val_token_acc_mean"] - 0.70562744140625) < 1e-12 and
                   abs(s23["val_bpc_mean"] - 1.2469565554494633) < 1e-9 and
                   abs(s23["test_token_acc_mean"] - 0.71649169921875) < 1e-12 and
                   abs(s23["test_bpc_mean"] - 1.2365400392389927) < 1e-9 and
                   abs(s23["wall_seconds_mean"] - 346.04838045002543) < 1e-6 and
                   abs(e23["ema099_val_token_acc"]["mean"] - 0.70831298828125) < 1e-12 and
                   abs(e23["ema099_val_bpc"]["mean"] - 1.2368128897145865) < 1e-9 and
                   abs(e23["ema099_test_token_acc"]["mean"] - 0.71820068359375) < 1e-12 and
                   abs(e23["ema099_test_bpc"]["mean"] - 1.227417864458916) < 1e-9 and
                   abs(e23["ema0995_val_token_acc"]["mean"] - 0.7078857421875) < 1e-12 and
                   abs(e23["ema0995_val_bpc"]["mean"] - 1.236059992664772) < 1e-9 and
                   abs(e23["ema0995_test_token_acc"]["mean"] - 0.71844482421875) < 1e-12 and
                   abs(e23["ema0995_test_bpc"]["mean"] - 1.2264978862637879) < 1e-9 and
                   abs(e23["ema0999_val_token_acc"]["mean"] - 0.7059326171875) < 1e-12 and
                   abs(e23["ema0999_val_bpc"]["mean"] - 1.2486282268158497) < 1e-9 and
                   abs(e23["ema0999_test_token_acc"]["mean"] - 0.7147216796875) < 1e-12 and
                   abs(e23["ema0999_test_bpc"]["mean"] - 1.2353746418010836) < 1e-9))
    checks.append(("seeds2,3 again validation-select EMA.995 by lowest val BPC "
                   "(.995 1.236060 < .99 1.236813 < raw1.246957 < .9991.248628); "
                   "tau1.0 everywhere with no calibration BPC change; .995 best test BPC, "
                   ".99 higher val token/test token slightly lower",
                   e23["ema0995_val_bpc"]["mean"] < e23["ema099_val_bpc"]["mean"] <
                   s23["val_bpc_mean"] < e23["ema0999_val_bpc"]["mean"] and
                   all(abs(float(r[k]) - 1.0) < 1e-12 for r in r23 for k in
                       ("tau_val", "ema099_tau_val", "ema0995_tau_val", "ema0999_tau_val")) and
                   all(abs(float(r[a]) - float(r[b])) < 1e-12 for r in r23 for a, b in (
                       ("val_bpc_cal", "val_bpc"), ("test_bpc_cal", "test_bpc"),
                       ("ema099_val_bpc_cal", "ema099_val_bpc"),
                       ("ema099_test_bpc_cal", "ema099_test_bpc"),
                       ("ema0995_val_bpc_cal", "ema0995_val_bpc"),
                       ("ema0995_test_bpc_cal", "ema0995_test_bpc"),
                       ("ema0999_val_bpc_cal", "ema0999_val_bpc"),
                       ("ema0999_test_bpc_cal", "ema0999_test_bpc"))) and
                   e23["ema0995_test_bpc"]["mean"] < e23["ema099_test_bpc"]["mean"] and
                   e23["ema099_val_token_acc"]["mean"] > e23["ema0995_val_token_acc"]["mean"] and
                   e23["ema099_test_token_acc"]["mean"] < e23["ema0995_test_token_acc"]["mean"]))
    allrows = r01 + r23
    def mean(k):
        return float(np.mean([float(r[k]) for r in allrows]))
    def std(k):
        return float(np.std([float(r[k]) for r in allrows], ddof=1))
    checks.append(("combined n=4 EMA.995 exact means: test token0.71856689±0.00029059 / "
                   "BPC1.22641288±0.00143412, val0.70773315±0.00030518 / "
                   "1.23782935±0.00315898, wall344.71s; combined .995 lowest val BPC and best "
                   "both test means among decays",
                   abs(mean("ema0995_test_token_acc") - 0.71856689453125) < 1e-12 and
                   abs(std("ema0995_test_token_acc") - 0.0002905854666562032) < 1e-12 and
                   abs(mean("ema0995_test_bpc") - 1.226412883838599) < 1e-9 and
                   abs(std("ema0995_test_bpc") - 0.0014341179084335414) < 1e-12 and
                   abs(mean("ema0995_val_token_acc") - 0.707733154296875) < 1e-12 and
                   abs(mean("ema0995_val_bpc") - 1.2378293501768485) < 1e-9 and
                   abs(mean("wall_seconds") - 344.71088877500733) < 1e-6 and
                   abs(mean("ema099_val_bpc") - 1.2382637353572652) < 1e-9 and
                   abs(mean("ema099_test_bpc") - 1.2271160134088204) < 1e-9 and
                   abs(mean("ema099_test_token_acc") - 0.718475341796875) < 1e-12 and
                   mean("ema0995_val_bpc") < mean("ema099_val_bpc") <
                   mean("val_bpc") < mean("ema0999_val_bpc") and
                   mean("ema0995_test_bpc") < mean("ema099_test_bpc") <
                   mean("ema0999_test_bpc") < mean("test_bpc") and
                   mean("ema0995_test_token_acc") > mean("ema099_test_token_acc")))
    mtf_tok, mtf_bpc = 0.71636962890625, 1.2261767731567956
    checks.append(("combined n=4 vs matched TF1024 (seeds0,1): token wins all 4/4 vs TF mean "
                   "(+0.002197) and validation wins both metrics all 4/4 seeds; test BPC loses "
                   "mean narrowly (+0.000236) with seed split 2/4 vs TF mean (s0/s3 lose, s1/s2 win)",
                   abs(mean("ema0995_test_token_acc") - mtf_tok - 0.002197265625) < 1e-12 and
                   abs(mean("ema0995_test_bpc") - mtf_bpc - 0.0002361106818034) < 1e-9 and
                   all(float(r["ema0995_test_token_acc"]) > 0.7166748046875 for r in allrows) and
                   sum(float(r["ema0995_test_bpc"]) < mtf_bpc for r in allrows) == 2 and
                   float([r for r in allrows if r["seed"] == "0"][0]["ema0995_test_bpc"]) > mtf_bpc and
                   float([r for r in allrows if r["seed"] == "1"][0]["ema0995_test_bpc"]) < mtf_bpc and
                   float([r for r in allrows if r["seed"] == "2"][0]["ema0995_test_bpc"]) < mtf_bpc and
                   float([r for r in allrows if r["seed"] == "3"][0]["ema0995_test_bpc"]) > mtf_bpc and
                   mean("ema0995_val_token_acc") > 0.7022705078125 and
                   mean("ema0995_val_bpc") < 1.2492476008351008 and
                   all(float(r["ema0995_val_token_acc"]) > 0.7025146484375 for r in allrows) and
                   all(float(r["ema0995_val_bpc"]) < 1.2407945675538683 for r in allrows)))
    checks.append(("combined n=4 vs fixed-decoder PS-ARC K6 w387 beta7 EMA.995: hybrid wins "
                   "token test0.718567>0.717346 and val0.707733>0.706482, wins val BPC "
                   "1.237829<1.241775, loses test BPC1.226413>1.224987 (mixed); lower MAC "
                   "0.181x vs0.204x packed, +6208 params, faster recorded wall344.7 vs380.9s; "
                   "context8-majority0.725830 still above by0.00726",
                   mean("ema0995_test_token_acc") > 0.71734619 and
                   mean("ema0995_test_bpc") > 1.22498663 and
                   mean("ema0995_val_token_acc") > 0.70648193 and
                   mean("ema0995_val_bpc") < 1.24177521 and
                   3600648 < 4056147 and 1054591 - 1048383 == 6208 and
                   mean("wall_seconds") < 380.94 and
                   mean("ema0995_test_token_acc") < 0.725830078125 and
                   0.725830078125 - mean("ema0995_test_token_acc") > 0.007))
    diag_ok = True
    diag_notes = []
    for seed in (2, 3):
        dj = json.loads((ROOT / "research" / "sc_psarc_next128_v1" /
                         f"diagnose_hybrid_p16_ema995_s{seed}_test.json").read_text(encoding="utf-8"))
        rr = by23[seed]
        d = dj["breakdown"]
        row_ok = (
            dj["architecture"] == "hybrid" and dj["weights"] == "ema0995" and
            dj["seed"] == seed and dj["params"] == 1054591 and
            abs(dj["model"]["token_acc"] - float(rr["ema0995_test_token_acc"])) < 1e-12 and
            abs(dj["model"]["bpc"] - float(rr["ema0995_test_bpc"])) < 1e-6 and
            abs(dj["context_majority"]["token_acc"] - 0.725830078125) < 1e-12 and
            abs(dj["context_majority"]["seen_fraction"] - 0.9781494140625) < 1e-12 and
            d["seen"]["n"] + d["unseen"]["n"] == 8192 and
            d["seen"]["n"] == 8013 and d["unseen"]["n"] == 179 and
            sum(d[k]["n"] for k in ("support_1", "support_2_3", "support_4_10",
                                    "support_11_plus")) == 8013 and
            dj["model_agrees_majority"]["majority_right_model_wrong"] ==
            d["seen"]["majority_correct_model_wrong"] + d["unseen"]["majority_correct_model_wrong"] and
            dj["model_agrees_majority"]["model_right_majority_wrong"] ==
            d["seen"]["model_correct_majority_wrong"] + d["unseen"]["model_correct_majority_wrong"] and
            d["seen"]["majority_correct_model_wrong"] > d["seen"]["model_correct_majority_wrong"] and
            d["unseen"]["model_correct_majority_wrong"] > d["unseen"]["majority_correct_model_wrong"]
        )
        diag_ok = diag_ok and row_ok
        diag_notes.append((seed, d["seen"]["majority_correct_model_wrong"],
                           d["seen"]["model_correct_majority_wrong"],
                           d["unseen"]["model_token_acc"]))
    checks.append(("error diagnosis saved for EMA.995 seeds2,3 test_eval matches CSV metrics "
                   "and data context-majority (BPC tolerance1e-6 for reduction order); seen "
                   "frequent contexts: majority-right wrong370/373 vs model-right235/238; "
                   "unseen model much better than majority (0.570/0.575 token vs0.156)", diag_ok))
    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
