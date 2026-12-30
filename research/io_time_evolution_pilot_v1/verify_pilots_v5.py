"""Consistency checks for same-budget ARC vs LoopedTransformer/MLP baseline pilot."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    checks = []
    rows = list(csv.DictReader(open(HERE / "io_time_vs_baselines_v2_runs.csv", encoding="utf-8")))
    s = json.load(open(HERE / "io_time_vs_baselines_v2_summary.json", encoding="utf-8"))
    curves = json.load(open(HERE / "io_time_vs_baselines_v2_curves.json", encoding="utf-8"))
    baselines = ("LT_d6_m16", "LT_d8_m24", "MLP_h112")
    checks.append(("baseline rows 3x2x4=24", len(rows) == 24))
    checks.append(("baseline matrix complete", {(r["model"], r["group"], int(r["seed"])) for r in rows}
                   == {(m, g, seed) for m in baselines for g in ("common", "heterogeneous")
                       for seed in range(9801, 9805)}))
    bad = []
    for m in baselines:
        for g in ("common", "heterogeneous"):
            rs = [r for r in rows if r["model"] == m and r["group"] == g]
            st = s["summary"][m][g]
            if len(rs) != 4 or st["n"] != 4 or \
               abs(float(np.median([float(r["test_max_nmse"]) for r in rs])) - st["median_test_max_nmse"]) > 1e-12 or \
               st["pass_test_001"] != sum(r["pass_test_001"] == "True" for r in rs):
                bad.append((m, g))
    checks.append(("baseline summary medians/passes match runs.csv", not bad))
    exp_pm = {"LT_d6_m16": (443, 6732), "LT_d8_m24": (785, 12432), "MLP_h112": (787, 672)}
    checks.append(("baseline params/MAC accounting",
                   all(s["summary"][m]["common"]["params"] == p and
                       s["summary"][m]["common"]["mac_per_example"] == mac
                       for m, (p, mac) in exp_pm.items()) and
                   s["summary"]["ARC_N28_D0"]["common"]["params"] == 784 and
                   s["summary"]["ARC_N28_D0"]["common"]["mac_per_example"] == 6272))
    # ARC dominance on these synthetic tasks (4-seed subset)
    for g in ("common", "heterogeneous"):
        a0 = s["summary"]["ARC_N28_D0"][g]
        for m in baselines:
            b = s["summary"][m][g]
            checks.append((f"ARC N28 D0 median test < {m} on {g}",
                           a0["median_test_max_nmse"] < b["median_test_max_nmse"] and
                           a0["pass_test_001"] >= b["pass_test_001"]))
    checks.append(("ARC D0/D2 pass 4/4 both groups",
                   all(s["summary"][f"ARC_N28_D{k}"][g]["pass_test_001"] == 4
                       for k in (0, 2) for g in ("common", "heterogeneous"))))
    checks.append(("LoopedTF d8 same params ~ ARC but ~2x MAC",
                   s["summary"]["LT_d8_m24"]["common"]["params"] == 785 and
                   s["summary"]["LT_d8_m24"]["common"]["mac_per_example"] == 12432))
    checks.append(("MLP h112 same params but fails heterogeneous (0/4)",
                   s["summary"]["MLP_h112"]["heterogeneous"]["pass_test_001"] == 0))
    checks.append(("baseline curves 24 x13 checkpoints finite",
                   len(curves) == 24 and all(len(c["curve"]) == 13 and
                                             all(np.isfinite(v[1]) for v in c["curve"])
                                             for c in curves)))
    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    a = s["summary"]["ARC_N28_D0"]
    for m in baselines:
        print(m, "common", round(s["summary"][m]["common"]["median_test_max_nmse"], 6),
              "hetero", round(s["summary"][m]["heterogeneous"]["median_test_max_nmse"], 6))
    print("ARC D0 common", round(a["common"]["median_test_max_nmse"], 6),
          "hetero", round(a["heterogeneous"]["median_test_max_nmse"], 6))


if __name__ == "__main__":
    main()
