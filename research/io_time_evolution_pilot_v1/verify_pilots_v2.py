"""Independent consistency checks for pilot_v2 and pilot_align_v1."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    checks = []
    rows = list(csv.DictReader(open(HERE / "io_time_v2_runs.csv", encoding="utf-8")))
    s = json.load(open(HERE / "io_time_v2_summary.json", encoding="utf-8"))
    curves = json.load(open(HERE / "io_time_v2_curves.json", encoding="utf-8"))
    checks.append(("v2 rows 2x5x8=80", len(rows) == 80))
    checks.append(("v2 all groups/clamps/seeds", {(r["group"], int(r["clamp_steps"]), int(r["seed"]))
                   for r in rows} == {(g, d, seed) for g in ("common", "heterogeneous")
                                      for d in (0, 2, 4, 6, 8) for seed in range(9801, 9809)}))
    checks.append(("v2 D0 gradient check exact 0",
                   all(float(r["grad_check_D0_max_diff"]) == 0.0 for r in rows
                       if int(r["clamp_steps"]) == 0 and int(r["seed"]) == 9801)))
    bad = []
    for g in ("common", "heterogeneous"):
        for d in (0, 2, 4, 6, 8):
            rs = [r for r in rows if r["group"] == g and int(r["clamp_steps"]) == d]
            st = s["summary"][g][f"D{d}"]
            mv = float(np.median([float(r["val_max_nmse_final"]) for r in rs]))
            mt = float(np.median([float(r["test_max_nmse"]) for r in rs]))
            if abs(mv - st["median_val_max_nmse"]) > 1e-12 or \
               abs(mt - st["median_test_max_nmse"]) > 1e-12 or \
               st["n"] != 8 or st["pass_test_001"] != sum(r["pass_test_001"] == "True" for r in rs) or \
               st["paired_test_wins_vs_D0"] != sum(
                   1 for r in rs
                   if float(r["test_max_nmse"]) <
                   next(float(x["test_max_nmse"]) for x in rows if x["group"] == g
                        and int(x["clamp_steps"]) == 0 and x["seed"] == r["seed"])):
                bad.append((g, d))
    checks.append(("v2 summary medians/passes match runs.csv", not bad))
    c0 = s["summary"]["common"]["D0"]["median_test_max_nmse"]
    c2 = s["summary"]["common"]["D2"]["median_test_max_nmse"]
    c6 = s["summary"]["common"]["D6"]["median_test_max_nmse"]
    h0 = s["summary"]["heterogeneous"]["D0"]["median_test_max_nmse"]
    h2 = s["summary"]["heterogeneous"]["D2"]["median_test_max_nmse"]
    checks.append(("v2 common D2/D6 median test < D0", c2 < c0 and c6 < c0))
    checks.append(("v2 heterogeneous D2 pass 8/8 vs D0 5/8 and median lower",
                   s["summary"]["heterogeneous"]["D2"]["pass_test_001"] == 8 and
                   s["summary"]["heterogeneous"]["D0"]["pass_test_001"] == 5 and h2 < h0))
    checks.append(("v2 curves 80 runs x 61 checkpoints finite",
                   len(curves) == 80 and all(len(c["curve"]) == 61 and
                                             all(np.isfinite(v[1]) for v in c["curve"])
                                             for c in curves)))

    arows = list(csv.DictReader(open(HERE / "io_time_align_v1_runs.csv", encoding="utf-8")))
    asum = json.load(open(HERE / "io_time_align_v1_summary.json", encoding="utf-8"))
    acur = json.load(open(HERE / "io_time_align_v1_curves.json", encoding="utf-8"))
    checks.append(("align rows 2x8=16", len(arows) == 16))
    checks.append(("align all arms/seeds", {(r["arm"], int(r["seed"])) for r in arows} ==
                   {(a, seed) for a in ("coord0", "readout_pair") for seed in range(9901, 9909)}))
    bad = []
    for a in ("coord0", "readout_pair"):
        rs = [r for r in arows if r["arm"] == a]
        st = asum["summary"][a]
        mv = float(np.median([float(r["val_max_nmse_final"]) for r in rs]))
        mt = float(np.median([float(r["test_max_nmse"]) for r in rs]))
        if abs(mv - st["median_val_max_nmse"]) > 1e-12 or \
           abs(mt - st["median_test_max_nmse"]) > 1e-12 or \
           st["n"] != 8 or st["pass_test_001"] != 8:
            bad.append(a)
    checks.append(("align summary medians/passes match runs.csv", not bad))
    checks.append(("align readout_pair median test and gate lower than coord0",
                   asum["summary"]["readout_pair"]["median_test_max_nmse"] <
                   asum["summary"]["coord0"]["median_test_max_nmse"] and
                   asum["summary"]["readout_pair"]["gate_01_median"] <
                   asum["summary"]["coord0"]["gate_01_median"] and
                   asum["summary"]["readout_pair"]["paired_test_wins_vs_coord0"] == 5))
    checks.append(("align curves 16 runs x 61 checkpoints finite",
                   len(acur) == 16 and all(len(c["curve"]) == 61 and
                                           all(np.isfinite(v[1]) for v in c["curve"])
                                           for c in acur)))
    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    print("v2 common D0/D2/D6 test med:", round(c0, 6), round(c2, 6), round(c6, 6))
    print("v2 hetero D0/D2 test med:", round(h0, 6), round(h2, 6))
    print("align coord0/readout_pair test med:",
          round(asum["summary"]["coord0"]["median_test_max_nmse"], 6),
          round(asum["summary"]["readout_pair"]["median_test_max_nmse"], 6))


if __name__ == "__main__":
    main()
