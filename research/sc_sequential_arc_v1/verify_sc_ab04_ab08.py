"""Verification for SC-AB04 autonomous/branch-commit and SC-AB08 runtime/cache pilots."""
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

    ab4 = list(csv.DictReader((HERE / "sc_ab04_main_runs.csv").open(encoding="utf-8")))
    s4 = json.loads((HERE / "sc_ab04_main_summary.json").read_text(encoding="utf-8"))["summary"]
    expected = {"T0_sameW", "T1_sameW", "T2_sameW", "T4_sameW", "T8_sameW", "T4_separateW"}
    by = {}
    bad = []
    for r in ab4:
        by.setdefault(r["variant"], []).append(r)
        if not np.isfinite(float(r["val_nmse"])) or not np.isfinite(float(r["test_nmse"])):
            bad.append((r["variant"], r["seed"], "nonfinite"))
    checks.append(("SC-AB04 6 variants x5 paired seeds=30 finite runs",
                   len(ab4) == 30 and set(by) == expected and not bad and
                   all(len(v) == 5 and tuple(sorted(int(r["seed"]) for r in v)) == (0, 1, 2, 3, 4)
                       for v in by.values())))
    bad = []
    for r in ab4:
        T = int(r["T"]); w = int(r["width"])
        same_W = r["same_W"] == "True"
        params = w * w * (1 if same_W else 2)
        mac = (3 + T) * w * w + 3 * w
        ok = (int(r["params"]) == params and int(r["mac_per_example"]) == mac and
              int(r["horizon"]) == 3 + T and int(r["readout_time"]) == 2 + T and
              int(r["width"]) == 64 and int(r["batch"]) == 128 and int(r["updates"]) == 800)
        if r["variant"] == "T4_separateW":
            ok = ok and T == 4 and not same_W and params == 8192
        if not ok:
            bad.append((r["variant"], r["seed"]))
    checks.append(("SC-AB04 params/MAC/horizon/readout accounting", not bad))
    bad = []
    for v, rs in by.items():
        s = s4[v]
        if s["n"] != 5 or abs(s["test_nmse_mean"] - float(np.mean([float(r["test_nmse"]) for r in rs]))) > 1e-9 or \
           abs(s["state_drift_ratio_mean"] - float(np.mean([float(r["branch_commit_state_drift_ratio"]) for r in rs]))) > 1e-9:
            bad.append(v)
    checks.append(("SC-AB04 summary recomputes from30 rows", not bad))
    # T=0 branch==commit exact drift0
    checks.append(("SC-AB04 T=0 branch/commit drift and next-input diff are0",
                   all(abs(float(r["branch_commit_state_drift_ratio"])) == 0.0 and
                       abs(float(r["branch_commit_next_input_state_rel_diff"])) == 0.0
                       for r in by["T0_sameW"])))
    def wins(a, b):
        return sum(float(by[a][i]["test_nmse"]) < float(by[b][i]["test_nmse"]) for i in range(5))
    def m(v):
        return s4[v]["test_nmse_mean"]
    checks.append(("SC-AB04 all6 variants pass5/5; more autonomous T lowers test NMSE "
                   "T0 0.000443 > T1 0.000163 > T2 0.000114 > T4 8.8e-5 > T8 4.6e-5 "
                   "(T4 beats T0 5/5, T8 beats T4 5/5); T4 separate W halves error (4.6e-5,4/5 wins) "
                   "but2x params same MAC; T8 separateW only3/5 wins",
                   all(s4[v]["pass_test_001"] == 5 for v in expected) and
                   m("T0_sameW") > m("T1_sameW") > m("T2_sameW") > m("T4_sameW") > m("T8_sameW") and
                   wins("T4_sameW", "T0_sameW") == 5 and wins("T8_sameW", "T4_sameW") == 5 and
                   m("T4_separateW") < 0.6 * m("T4_sameW") and
                   wins("T4_separateW", "T4_sameW") == 4 and
                   wins("T8_sameW", "T4_separateW") == 3 and
                   s4["T4_separateW"]["params"] == 8192 and
                   s4["T4_separateW"]["mac_per_example"] == s4["T4_sameW"]["mac_per_example"]))
    checks.append(("SC-AB04 branch vs commit: for T>=1 state drift ratio>1.6, next-input state "
                   "rel diff>1.4 and readout diff~0.05-0.08; nonmutating branch and committed state "
                   "diverge strongly for future tokens",
                   all(s4[v]["state_drift_ratio_mean"] > 1.6 and
                       s4[v]["next_input_state_rel_diff_mean"] > 1.4 and
                       s4[v]["next_input_readout_abs_diff_mean"] > 0.04
                       for v in ("T1_sameW", "T2_sameW", "T4_sameW", "T8_sameW"))))

    ab8 = json.loads((HERE / "sc_ab08_runtime_main.json").read_text(encoding="utf-8"))
    rows = ab8["rows"]
    checks.append(("SC-AB08 4 rows (FP32/BF16 x batch1/512), both cached and full timings positive",
                   len(rows) == 4 and
                   set((r["dtype"], r["batch"]) for r in rows) ==
                   {("fp32", 1), ("fp32", 512), ("bf16", 1), ("bf16", 512)} and
                   all(r["cached_extension_ms_median"] > 0 and
                       r["full_prefill_ms_median"] > 0 for r in rows)))
    bad = []
    for r in rows:
        L, M, N, D, B = 8, 8, 1024, 4, r["batch"]
        it = 4 if r["dtype"] == "fp32" else 2
        if abs(r["state_bytes_per_sequence"] - N * it) > 1e-9 or \
           abs(r["state_bytes_batch"] - B * N * it) > 1e-9 or \
           int(r["cached_extension_MAC"]) != M * (N * N + N * D) or \
           int(r["full_prefill_MAC"]) != (L + M) * (N * N + N * D) or \
           abs(r["MAC_saved_fraction"] - L / (L + M)) > 1e-12 or \
           abs(r["full_over_cached_latency_ratio"] - r["full_prefill_ms_median"] / r["cached_extension_ms_median"]) > 1e-12 or \
           float(r["max_abs_state_diff_full_vs_cached"]) != 0.0:
            bad.append((r["dtype"], r["batch"]))
    checks.append(("SC-AB08 cached vs full state max diff0; state bytes/MAC/tape/ratio formulas exact",
                   not bad))
    # Result-specific assertions (timing/correctness):
    checks.append(("SC-AB08 cached prefix extension is faster than full replay for all4 dtype/batch rows",
                   all(r["full_over_cached_latency_ratio"] > 1.0 for r in rows)))

    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
