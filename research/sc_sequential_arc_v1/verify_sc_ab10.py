"""Verification for SC-AB10 selective carry/gate/extra-matrix/stability pilot."""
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
    rows = list(csv.DictReader((HERE / "sc_ab10_main_runs.csv").open(encoding="utf-8")))
    summ = json.loads((HERE / "sc_ab10_main_summary.json").read_text(encoding="utf-8"))["summary"]
    expected = {"AB10_separate_ingest_auto", "AB10_periodic2",
                "AB10_selective_gate", "AB10_orth_reg1e3"}
    by = {}
    bad = []
    for r in rows:
        by.setdefault(r["variant"], []).append(r)
        if not np.isfinite(float(r["val_max_nmse"])) or not np.isfinite(float(r["test_max_nmse"])):
            bad.append((r["variant"], r["seed"], "nonfinite"))
    checks.append(("SC-AB10 4 variants x5 paired seeds=20 finite runs",
                   len(rows) == 20 and set(by) == expected and not bad and
                   all(len(v) == 5 and tuple(sorted(int(r["seed"]) for r in v)) == (0, 1, 2, 3, 4)
                       for v in by.values())))
    bad = []
    for r in rows:
        if r["variant"] in ("AB10_separate_ingest_auto", "AB10_periodic2"):
            ok = int(r["params"]) == 8192 and int(r["mac_per_example"]) == 65728
        elif r["variant"] == "AB10_selective_gate":
            ok = int(r["params"]) == 4224 and int(r["mac_per_example"]) == 67776
        else:
            ok = int(r["params"]) == 4096 and int(r["mac_per_example"]) == 65728
        if not ok or int(r["width"]) != 64 or int(r["horizon"]) != 16 or r["times"] != "[7, 11, 15]":
            bad.append((r["variant"], r["seed"]))
    checks.append(("SC-AB10 params/MAC/protocol accounting", not bad))
    bad = []
    for v, rs in by.items():
        s = summ["variants"][v]
        if s["n"] != 5 or abs(s["test_max_nmse_mean"] -
                             float(np.mean([float(r["test_max_nmse"]) for r in rs]))) > 1e-9:
            bad.append(v)
    ref = summ["reference_seq_fixed_prestate"]
    packed = summ["reference_packed_oneshot"]
    checks.append(("SC-AB10 summary recomputes and references match SC pilot (seq prestate0.000340, "
                   "packed0.000159)",
                   not bad and abs(ref["test_max_nmse_mean"] - 0.000340) < 1e-5 and
                   abs(packed["test_max_nmse_mean"] - 0.000159) < 1e-5))
    var = summ["variants"]
    checks.append(("SC-AB10 separate ingestion/autonomous W improves fixed-prestate seq 5/5 "
                   "(0.000132 vs0.000340,2.57x lower) and beats packed one-shot3/5 on mean "
                   "(0.000132 vs0.000159) but uses2x params8192 at same MAC; periodic2 also beats "
                   "seq5/5 (0.000199) but packed only2/5; selective gate fails0/5 (0.2006, ~591x); "
                   "orth-reg neutral (0.000336, seq3/5 wins, packed0/5)",
                   var["AB10_separate_ingest_auto"]["pass_test_001"] == 5 and
                   var["AB10_separate_ingest_auto"]["paired_wins_vs_seq_fixed_prestate"] == 5 and
                   var["AB10_separate_ingest_auto"]["test_max_nmse_mean"] < 0.4 * ref["test_max_nmse_mean"] and
                   var["AB10_separate_ingest_auto"]["paired_wins_vs_packed"] == 3 and
                   var["AB10_separate_ingest_auto"]["test_max_nmse_mean"] < packed["test_max_nmse_mean"] and
                   var["AB10_separate_ingest_auto"]["params"] == 8192 and
                   var["AB10_periodic2"]["pass_test_001"] == 5 and
                   var["AB10_periodic2"]["paired_wins_vs_seq_fixed_prestate"] == 5 and
                   var["AB10_periodic2"]["test_max_nmse_mean"] < 0.7 * ref["test_max_nmse_mean"] and
                   var["AB10_periodic2"]["paired_wins_vs_packed"] == 2 and
                   var["AB10_selective_gate"]["pass_test_001"] == 0 and
                   var["AB10_selective_gate"]["test_max_nmse_mean"] > 100.0 * ref["test_max_nmse_mean"] and
                   var["AB10_orth_reg1e3"]["pass_test_001"] == 5 and
                   var["AB10_orth_reg1e3"]["paired_wins_vs_seq_fixed_prestate"] == 3 and
                   var["AB10_orth_reg1e3"]["paired_wins_vs_packed"] == 0 and
                   abs(var["AB10_orth_reg1e3"]["test_max_nmse_mean"] - ref["test_max_nmse_mean"]) < 0.1 * ref["test_max_nmse_mean"]))

    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
