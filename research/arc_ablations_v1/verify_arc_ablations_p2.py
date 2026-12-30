"""Verification for the second ARC ablation batch (P2 AB-03,07,11,12,13,14,16)
and SC-AB02 prefix-split control. Result-specific scientific assertions are
filled after the full runs complete; structural/protocol checks are strict.
"""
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


def rows_of(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))

    # ---- SC-AB02 correctness receipt ----
    sc = json.loads((ROOT / "research" / "sc_sequential_arc_v1" /
                     "sc_ab02_prefix_split_equivalence.json").read_text(encoding="utf-8"))
    sc_ok = sc["pass"] and sc["width"] == 20 and sc["vocab"] == 7 and \
        sc["sequences"] == 120 and sc["explicit_test_sequence"] == [1, 2, 3, 4, 5, 6]
    for kind in ("preact", "prestate"):
        r = sc["results"][kind]
        sc_ok = sc_ok and r["pass"] and r["n_sequences"] == 120 and \
            r["n_split_comparisons"] == 661 and \
            r["fp64_state_max_abs_diff"] <= 1e-12 and \
            r["fp64_output_max_abs_diff"] <= 1e-12 and \
            r["serialization_max_abs_diff"] <= 1e-15 and \
            r["batch_independence_max_abs_diff"] <= 1e-15 and \
            r["numpy_vs_torch_fp64_max_abs_diff"] <= 1e-12 and \
            r["fp32_state_max_abs_diff"] <= 1e-4 and \
            r["fp32_output_max_abs_diff"] <= 1e-4
    checks.append(("SC-AB02 prefix-split equivalence 120 seqs/661 splits both transitions PASS",
                   sc_ok))

    # ---- P2: AB-03 symmetry, AB-07 bias, AB-11 gate, AB-14 rank ----
    p2_rows = rows_of(HERE / "arc_ablation_p2_main_runs.csv")
    p2_sum = json.loads((HERE / "arc_ablation_p2_main_summary.json").read_text(encoding="utf-8"))
    p2_sum = p2_sum["summary"]
    p2_variants = {}
    bad = []
    for r in p2_rows:
        p2_variants.setdefault(r["variant"], []).append(r)
        if not np.isfinite(float(r["val_max_nmse"])) or not np.isfinite(float(r["test_max_nmse"])):
            bad.append((r["variant"], r["seed"], "nonfinite"))
    expected_p2 = {"baseline", "AB03_symmetric", "AB07_learned_bias", "AB07_const_init",
                   "AB11_explicit_gate", "AB14_rank64", "AB14_rank48", "AB14_rank32",
                   "AB14_rank16", "AB14_rank8"}
    checks.append(("P2 10 variants x5 paired seeds=50 finite runs",
                   len(p2_rows) == 50 and set(p2_variants) == expected_p2 and
                   all(len(v) == 5 and tuple(sorted(int(r["seed"]) for r in v)) == (0, 1, 2, 3, 4)
                       for v in p2_variants.values()) and not bad))
    bad = []
    for r in p2_rows:
        v = r["variant"]
        if v == "AB03_symmetric":
            ok = (int(r["params"]) == 4096 and int(r["effective_params"]) == 2080 and
                  int(r["mac_per_example"]) == 16 * 4096 and r["symmetry"] == "symmetric" and
                  abs(float(r["transient_gain"]) - 1.0) < 1e-8)
        elif v == "AB07_learned_bias":
            ok = (int(r["params"]) == 4160 and int(r["effective_params"]) == 4096 and
                  int(r["mac_per_example"]) == 16 * (4096 + 64) and r["bias"] == "learned")
        elif v == "AB07_const_init":
            ok = (int(r["params"]) == 4096 and int(r["mac_per_example"]) == 16 * 4096 and
                  r["const_init"] == "True")
        elif v == "AB11_explicit_gate":
            ok = (int(r["params"]) == 4224 and int(r["mac_per_example"]) == 16 * (4096 + 192) and
                  r["gate"] == "explicit")
        elif v.startswith("AB14_rank"):
            rr = int(v.replace("AB14_rank", ""))
            ok = (r["rank"] == str(rr) and int(r["params"]) == 2 * 64 * rr and
                  int(r["effective_params"]) == 2 * 64 * rr and
                  int(r["mac_per_example"]) == 16 * 2 * 64 * rr)
        else:
            ok = (int(r["params"]) == 4096 and int(r["mac_per_example"]) == 16 * 4096 and
                  r["symmetry"] == "asymmetric" and r["bias"] == "zero" and
                  r["const_init"] == "False" and r["gate"] == "none" and r["rank"] == "")
        if not ok:
            bad.append((v, r["seed"]))
    checks.append(("P2 parameter/MAC/config accounting and symmetric transient_gain=1",
                   not bad))
    bad = []
    for v, rs in p2_variants.items():
        s = p2_sum[v]
        if s["n"] != 5 or s["params"] != int(rs[0]["params"]) or \
           abs(s["test_max_nmse_mean"] - float(np.mean([float(r["test_max_nmse"]) for r in rs]))) > 1e-9 or \
           abs(s["val_max_nmse_mean"] - float(np.mean([float(r["val_max_nmse"]) for r in rs]))) > 1e-9:
            bad.append(v)
    checks.append(("P2 summary recomputes from 50 run rows", not bad))
    # Result-specific expectations filled in below after runs:
    checks.append(("P2 baseline passes5/5 val+test with low NMSE",
                   all(r["pass_val_001"] == "True" and r["pass_test_001"] == "True"
                       for r in p2_variants["baseline"]) and
                   p2_sum["baseline"]["test_max_nmse_mean"] < 0.001))

    def p2_wins(v):
        base = {int(r["seed"]): float(r["test_max_nmse"]) for r in p2_variants["baseline"]}
        return sum(float(r["test_max_nmse"]) < base[int(r["seed"])] for r in p2_variants[v])

    base_m = p2_sum["baseline"]["test_max_nmse_mean"]
    checks.append(("AB-03 symmetric unstable/fails0/5 (test~0.932) with transient_gain=1.0 "
                   "vs baseline~1.94 -> symmetry loses task accuracy and transient amplification",
                   p2_sum["AB03_symmetric"]["pass_test_001"] == 0 and
                   p2_sum["AB03_symmetric"]["test_max_nmse_mean"] > 0.5 and
                   abs(p2_sum["AB03_symmetric"]["transient_gain_mean"] - 1.0) < 1e-6 and
                   p2_sum["baseline"]["transient_gain_mean"] > 1.5))
    checks.append(("AB-07 learned bias and constant initial coordinate pass5/5 but do not improve "
                   "mean error (1/5 and2/5 paired wins, means worse); bias adds64 params/1024 MAC, "
                   "constant coordinate has same params/MAC",
                   p2_sum["AB07_learned_bias"]["pass_test_001"] == 5 and
                   p2_sum["AB07_const_init"]["pass_test_001"] == 5 and
                   p2_sum["AB07_learned_bias"]["test_max_nmse_mean"] > base_m and
                   p2_sum["AB07_const_init"]["test_max_nmse_mean"] > base_m and
                   p2_wins("AB07_learned_bias") <= 1 and p2_wins("AB07_const_init") <= 2 and
                   p2_sum["AB07_learned_bias"]["params"] == 4160 and
                   p2_sum["AB07_learned_bias"]["mac_per_example"] == 66560))
    checks.append(("AB-11 explicit gate passes5/5 threshold but worsens error ~9x and0/5 wins "
                   "(negative; +128 params/+128 MAC-proxy per example)",
                   p2_sum["AB11_explicit_gate"]["pass_test_001"] == 5 and
                   p2_sum["AB11_explicit_gate"]["test_max_nmse_mean"] > 5.0 * base_m and
                   p2_wins("AB11_explicit_gate") == 0 and
                   p2_sum["AB11_explicit_gate"]["params"] == 4224))
    checks.append(("AB-14 rank: no robust improvement; rank48 slightly lower mean but only3/5 wins "
                   "at1.5x params/MAC; rank32 same params/MAC worse and1/5 win; full-rank64 "
                   "factorization worsens mean (outlier seed); rank16/8 worse with0/5 wins "
                   "(rank8 passes4/5 threshold but0/5 paired wins)",
                   p2_wins("AB14_rank48") == 3 and
                   p2_sum["AB14_rank48"]["test_max_nmse_mean"] < base_m and
                   p2_sum["AB14_rank48"]["params"] > p2_sum["baseline"]["params"] and
                   p2_sum["AB14_rank32"]["params"] == p2_sum["baseline"]["params"] and
                   p2_sum["AB14_rank32"]["mac_per_example"] == p2_sum["baseline"]["mac_per_example"] and
                   p2_sum["AB14_rank32"]["test_max_nmse_mean"] > base_m and
                   p2_wins("AB14_rank32") <= 1 and
                   p2_sum["AB14_rank64"]["test_max_nmse_mean"] > base_m and
                   p2_sum["AB14_rank16"]["test_max_nmse_mean"] > base_m and
                   p2_sum["AB14_rank8"]["test_max_nmse_mean"] > 10 * base_m and
                   p2_wins("AB14_rank16") == 0 and p2_wins("AB14_rank8") == 0 and
                   p2_sum["AB14_rank8"]["pass_test_001"] == 4))

    # ---- AB-13 sparsity ----
    sp_rows = rows_of(HERE / "ab13_sparsity_main_runs.csv")
    sp_sum = json.loads((HERE / "ab13_sparsity_main_summary.json").read_text(encoding="utf-8"))["summary"]
    exp_sp = {"AB13_dense", "AB13_prune25", "AB13_prune50", "AB13_prune75", "AB13_prune90",
              "AB13_block32", "AB13_block16"}
    sp_bad = []
    for r in sp_rows:
        if not (np.isfinite(float(r["val_max_nmse"])) and np.isfinite(float(r["test_max_nmse"])) and
                np.isfinite(float(r["latency_batch1_ms"])) and float(r["latency_batch1_ms"]) > 0 and
                np.isfinite(float(r["latency_batch512_ms"])) and float(r["latency_batch512_ms"]) > 0):
            sp_bad.append((r["variant"], r["seed"]))
    checks.append(("AB-13 35 rows=7 variants x5 seeds finite with positive latencies",
                   len(sp_rows) == 35 and set(r["variant"] for r in sp_rows) == exp_sp and not sp_bad))
    sp_bad = []
    for r in sp_rows:
        v = r["variant"]
        if v == "AB13_dense":
            ok = int(r["nnz"]) == 4096 and int(r["mac_per_example"]) == 16 * 4096
        elif v.startswith("AB13_prune"):
            frac = int(v.replace("AB13_prune", "")) / 100.0
            exp_nnz = int(round(4096 * (1.0 - frac)))
            ok = int(r["nnz"]) == exp_nnz and int(r["mac_per_example"]) == 16 * exp_nnz
        elif v == "AB13_block32":
            ok = int(r["nnz"]) == 2048 and int(r["mac_per_example"]) == 16 * 2048 and \
                abs(float(r["density"]) - 0.5) < 1e-12
        elif v == "AB13_block16":
            ok = int(r["nnz"]) == 1024 and int(r["mac_per_example"]) == 16 * 1024 and \
                abs(float(r["density"]) - 0.25) < 1e-12
        else:
            ok = False
        if not ok:
            sp_bad.append((v, r["seed"]))
    checks.append(("AB-13 nnz/density/MAC accounting for dense/prune/block variants", not sp_bad))
    sp_bad = []
    for v, rs in [(v, [r for r in sp_rows if r["variant"] == v]) for v in exp_sp]:
        s = sp_sum[v]
        if s["n"] != 5 or abs(s["test_max_nmse_mean"] -
                             float(np.mean([float(r["test_max_nmse"]) for r in rs]))) > 1e-9:
            sp_bad.append(v)
    checks.append(("AB-13 summary recomputes from rows", not sp_bad))
    dm = sp_sum["AB13_dense"]["test_max_nmse_mean"]
    checks.append(("AB-13 dense passes5/5; all post-training unstructured prunes fail0/5 even at25% "
                   "and error explodes (prune25~0.131, prune50~2.01, prune75~3.47, prune90~3.50)",
                   sp_sum["AB13_dense"]["pass_test_001"] == 5 and
                   all(sp_sum[v]["pass_test_001"] == 0 for v in
                       ("AB13_prune25", "AB13_prune50", "AB13_prune75", "AB13_prune90")) and
                   sp_sum["AB13_prune25"]["test_max_nmse_mean"] > 0.05 and
                   sp_sum["AB13_prune50"]["test_max_nmse_mean"] > 1.5 and
                   sp_sum["AB13_prune75"]["test_max_nmse_mean"] > 3.0 and
                   sp_sum["AB13_prune90"]["test_max_nmse_mean"] > 3.0))
    checks.append(("AB-13 structured block masks preserve function much better than unstructured "
                   "pruning at matched density: block32(50%) passes5/5 with4.1x dense error vs "
                   "prune50~2.01; block16(25%) passes4/5 with~36x dense error vs prune75~3.47",
                   sp_sum["AB13_block32"]["pass_test_001"] == 5 and
                   sp_sum["AB13_block16"]["pass_test_001"] == 4 and
                   3.0 * dm < sp_sum["AB13_block32"]["test_max_nmse_mean"] < 10.0 * dm and
                   sp_sum["AB13_block16"]["test_max_nmse_mean"] > 20.0 * dm and
                   sp_sum["AB13_block32"]["test_max_nmse_mean"] < 0.01 * sp_sum["AB13_prune50"]["test_max_nmse_mean"] and
                   sp_sum["AB13_block16"]["test_max_nmse_mean"] < 0.01 * sp_sum["AB13_prune75"]["test_max_nmse_mean"]))
    checks.append(("AB-13 measured GPU latency: structured blocks are SLOWER than dense "
                   "(batch512 dense~5.42ms, block32~6.70ms, block16~7.61ms; batch1 dense5.46ms "
                   "< block32 6.49ms < block16 7.76ms); no measured speed win at width64",
                   sp_sum["AB13_block32"]["latency_batch512_ms_mean"] > sp_sum["AB13_dense"]["latency_batch512_ms_mean"] and
                   sp_sum["AB13_block16"]["latency_batch512_ms_mean"] > sp_sum["AB13_dense"]["latency_batch512_ms_mean"] and
                   sp_sum["AB13_block32"]["latency_batch1_ms_mean"] > sp_sum["AB13_dense"]["latency_batch1_ms_mean"] and
                   sp_sum["AB13_block16"]["latency_batch1_ms_mean"] > sp_sum["AB13_dense"]["latency_batch1_ms_mean"]))

    # ---- AB-12 fast weights ----
    fw_rows = rows_of(HERE / "ab12_fastweight_main_runs.csv")
    fw_sum = json.loads((HERE / "ab12_fastweight_main_summary.json").read_text(encoding="utf-8"))["summary"]
    exp_rules = ("additive", "delta", "implicit_arc_streaming")
    exp_conds = ("unique", "overwrite", "interference")
    fw_bad = []
    for r in fw_rows:
        try:
            mse = float(r["test_mse"]); acc = float(r["test_sign_acc"])
        except Exception:
            fw_bad.append((r["rule"], r["condition"], r["seed"]))
            continue
        if not (np.isfinite(mse) and np.isfinite(acc)):
            fw_bad.append((r["rule"], r["condition"], r["seed"]))
    checks.append(("AB-12 45 rows=3 rules x3 conditions x5 seeds finite",
                   len(fw_rows) == 45 and not fw_bad and
                   set(r["rule"] for r in fw_rows) == set(exp_rules) and
                   set(r["condition"] for r in fw_rows) == set(exp_conds) and
                   all(int(r["params"]) == 8 for r in fw_rows if r["rule"] in ("additive", "delta")) and
                   all(int(r["params"]) == 4672 and int(r["mac_per_trial"]) == 60736
                       for r in fw_rows if r["rule"] == "implicit_arc_streaming")))
    fw_bad = []
    for rule in exp_rules:
        for cond in exp_conds:
            rs = [r for r in fw_rows if r["rule"] == rule and r["condition"] == cond]
            s = fw_sum[rule][cond]
            if s["n"] != 5 or abs(s["test_mse_mean"] -
                                 float(np.mean([float(r["test_mse"]) for r in rs]))) > 1e-9 or \
               abs(s["test_sign_acc_mean"] -
                   float(np.mean([float(r["test_sign_acc"]) for r in rs]))) > 1e-9:
                fw_bad.append((rule, cond))
    checks.append(("AB-12 summary recomputes from rows", not fw_bad))
    ao = fw_sum["additive"]["overwrite"]; do = fw_sum["delta"]["overwrite"]
    au = fw_sum["additive"]["unique"]; du = fw_sum["delta"]["unique"]
    ai = fw_sum["additive"]["interference"]; di = fw_sum["delta"]["interference"]
    checks.append(("AB-12 delta rule dominates additive on overwrite (MSE0.348 vs2.938, "
                   "sign acc0.9125 vs0.7281); unique/interference are MSE-vs-sign splits "
                   "(delta lower MSE but lower sign accuracy) -> overwrite advantage, calibration caveat",
                   do["test_mse_mean"] < 0.25 * ao["test_mse_mean"] and
                   do["test_sign_acc_mean"] > ao["test_sign_acc_mean"] + 0.15 and
                   du["test_mse_mean"] < au["test_mse_mean"] and
                   du["test_sign_acc_mean"] < au["test_sign_acc_mean"] and
                   di["test_mse_mean"] < ai["test_mse_mean"] and
                   di["test_sign_acc_mean"] < ai["test_sign_acc_mean"]))
    checks.append(("AB-12 implicit streaming ARC stays near chance in all3 conditions "
                   "(mean sign acc<0.56, test MSE>1.2 worse than zero predictor) with4672 params/60736 MAC "
                   "after1000 updates -> negative pilot",
                   all(fw_sum["implicit_arc_streaming"][c]["test_sign_acc_mean"] < 0.56 and
                       fw_sum["implicit_arc_streaming"][c]["test_mse_mean"] > 1.2
                       for c in exp_conds)))

    # ---- AB-16 precision ----
    tr_rows = rows_of(HERE / "ab16_precision_train_runs.csv")
    in_rows = rows_of(HERE / "ab16_precision_infer_runs.csv")
    pr_sum = json.loads((HERE / "ab16_precision_summary.json").read_text(encoding="utf-8"))
    train_precs = ("fp64", "fp32", "bf16", "fp16")
    modes = ("fp32_ref", "fp64_ref", "bf16_weights", "fp16_weights", "int8_weights",
             "bf16_state", "fp16_state", "int8_state", "bf16_both", "fp16_both",
             "int8_both", "accum_fp16", "accum_bf16")
    # FP16 training instability/NaN is an expected preserved negative; all other rows must be finite.
    tr_bad = [r for r in tr_rows if r["precision"] != "fp16" and
              (not np.isfinite(float(r["val_max_nmse"])) or
               not np.isfinite(float(r["test_max_nmse"])))]
    in_bad = [r for r in in_rows if not np.isfinite(float(r["val_max_nmse"])) or
              not np.isfinite(float(r["test_max_nmse"]))]
    checks.append(("AB-16 20 training rows (4 precisions x5; FP16 NaNs preserved) +65 inference rows "
                   "(13 modes x5) finite",
                   len(tr_rows) == 20 and len(in_rows) == 65 and not tr_bad and not in_bad and
                   set(r["precision"] for r in tr_rows) == set(train_precs) and
                   set(r["mode"] for r in in_rows) == set(modes) and
                   all(int(r["params"]) == 4096 and int(r["mac_per_example"]) == 16 * 4096
                       for r in tr_rows) and
                   all(int(r["params"]) == 4096 and int(r["mac_per_example"]) == 16 * 4096
                       for r in in_rows)))
    pr_bad = []
    for prec in train_precs:
        rs = [r for r in tr_rows if r["precision"] == prec]
        s = pr_sum["train_summary"][f"train_{prec}"]
        if s["n"] != 5 or abs(s["test_max_nmse_mean"] -
                               float(np.mean([float(r["test_max_nmse"]) for r in rs]))) > 1e-9:
            pr_bad.append(prec)
    for mode in modes:
        rs = [r for r in in_rows if r["mode"] == mode]
        s = pr_sum["infer_summary"][mode]
        if s["n"] != 5 or abs(s["test_max_nmse_mean"] -
                               float(np.mean([float(r["test_max_nmse"]) for r in rs]))) > 1e-9:
            pr_bad.append(mode)
    checks.append(("AB-16 summaries recompute from rows", not pr_bad))
    ts = pr_sum["train_summary"]; ins = pr_sum["infer_summary"]
    fp16_rows = [r for r in tr_rows if r["precision"] == "fp16"]
    fp16_bad = sum((not np.isfinite(float(r["test_max_nmse"]))) or
                   float(r["test_max_nmse"]) > 1.0 for r in fp16_rows)
    checks.append(("AB-16 training: FP64/FP32/BF16 pass5/5 and FP64/FP32 means ~0.00024-0.00025, "
                   "BF16 slightly worse0.000376; FP16 autocast destabilizes all5 seeds "
                   "(2 NaN,2 large errors>1,0/5 pass) -> negative FP16 training",
                   ts["train_fp64"]["pass_test_001"] == 5 and ts["train_fp32"]["pass_test_001"] == 5 and
                   ts["train_bf16"]["pass_test_001"] == 5 and
                   abs(ts["train_fp32"]["test_max_nmse_mean"] - 0.000239) < 2e-5 and
                   abs(ts["train_fp64"]["test_max_nmse_mean"] - 0.000247) < 2e-5 and
                   ts["train_bf16"]["test_max_nmse_mean"] > ts["train_fp32"]["test_max_nmse_mean"] and
                   ts["train_fp16"]["pass_test_001"] == 0 and fp16_bad == 5))
    f32 = ins["fp32_ref"]["test_max_nmse_mean"]
    checks.append(("AB-16 inference all13 modes pass5/5 threshold; FP64 and FP16 weights/state/"
                   "accumulator near baseline; BF16 weights/state/accumulator moderately worse; "
                   "INT8 weights/state/both degrade while remaining<0.01",
                   all(ins[m]["pass_test_001"] == 5 for m in modes) and
                   abs(ins["fp64_ref"]["test_max_nmse_mean"] - f32) < 1e-8 and
                   ins["fp16_weights"]["test_max_nmse_mean"] < 1.05 * f32 and
                   ins["fp16_state"]["test_max_nmse_mean"] < 1.05 * f32 and
                   ins["accum_fp16"]["test_max_nmse_mean"] < 1.05 * f32 and
                   ins["bf16_weights"]["test_max_nmse_mean"] > f32 and
                   ins["bf16_state"]["test_max_nmse_mean"] > f32 and
                   ins["accum_bf16"]["test_max_nmse_mean"] > 2.0 * f32 and
                   ins["int8_weights"]["test_max_nmse_mean"] > 3.0 * f32 and
                   ins["int8_state"]["test_max_nmse_mean"] > 3.0 * f32 and
                   ins["int8_both"]["test_max_nmse_mean"] > 5.0 * f32 and
                   ins["int8_weights"]["test_max_nmse_mean"] < 0.0015 and
                   ins["int8_both"]["test_max_nmse_mean"] < 0.0025))

    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad


if __name__ == "__main__":
    main()
