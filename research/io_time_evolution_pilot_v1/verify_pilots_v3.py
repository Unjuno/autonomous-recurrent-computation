"""Independent consistency checks for token sequence pilot and align v2."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    checks = []
    # ---- token sequence reversal ----
    rows = list(csv.DictReader(open(HERE / "io_time_token_seq_v1_runs.csv", encoding="utf-8")))
    s = json.load(open(HERE / "io_time_token_seq_v1_summary.json", encoding="utf-8"))
    curves = json.load(open(HERE / "io_time_token_seq_v1_curves.json", encoding="utf-8"))
    checks.append(("token runs 3 arms x4 seeds", len(rows) == 12))
    checks.append(("token arms/seeds complete",
                   {(r["arm"], int(r["seed"])) for r in rows} ==
                   {(a, seed) for a in ("oneshot", "time_coord0", "time_readout")
                    for seed in (2101, 2102, 2103, 2104)}))
    checks.append(("token oneshot gradient check exact 0",
                   [r for r in rows if r["arm"] == "oneshot" and r["seed"] == "2101"][0]["grad_check_D0_max_diff"]
                   == "0.0"))
    bad = []
    for a in ("oneshot", "time_coord0", "time_readout"):
        rs = [r for r in rows if r["arm"] == a]
        st = s["summary"][a]
        if abs(float(np.median([float(r["test_mse"]) for r in rs])) - st["median_test_mse"]) > 1e-12 or \
           abs(float(np.median([float(r["test_exact_acc"]) for r in rs])) - st["median_test_exact_acc"]) > 1e-12:
            bad.append(a)
    checks.append(("token summary medians match runs.csv", not bad))
    checks.append(("token oneshot much better than time-evolved inputs",
                   s["summary"]["oneshot"]["median_test_exact_acc"] > 0.99 and
                   s["summary"]["time_coord0"]["median_test_exact_acc"] < 0.2 and
                   s["summary"]["time_readout"]["median_test_exact_acc"] < 0.1))
    checks.append(("token curves 12 runs x21 checkpoints finite",
                   len(curves) == 12 and all(len(c["curve"]) == 21 and
                                             all(np.isfinite(v[1]) and np.isfinite(v[2]) and np.isfinite(v[3])
                                                 for v in c["curve"]) for c in curves)))
    # 6k follow-up
    rows6 = list(csv.DictReader(open(HERE / "io_time_token_seq_v1_6k_runs.csv", encoding="utf-8")))
    s6 = json.load(open(HERE / "io_time_token_seq_v1_6k_summary.json", encoding="utf-8"))
    checks.append(("token 6k rows 2 arms x4 seeds", len(rows6) == 8))
    checks.append(("token 6k still below oneshot baseline",
                   s6["summary"]["time_coord0"]["median_test_exact_acc"] < 0.6 and
                   s6["summary"]["time_readout"]["median_test_exact_acc"] < 0.5 and
                   s6["summary"]["time_coord0"]["median_test_exact_acc"] >
                   s["summary"]["time_coord0"]["median_test_exact_acc"]))

    # ---- alignment v2 (widths/controls/replication) ----
    arows = list(csv.DictReader(open(HERE / "io_time_align_v2_runs.csv", encoding="utf-8")))
    asum = json.load(open(HERE / "io_time_align_v2_summary.json", encoding="utf-8"))
    acur = json.load(open(HERE / "io_time_align_v2_curves.json", encoding="utf-8"))
    checks.append(("align_v2 rows 2x3x8=48", len(arows) == 48))
    checks.append(("align_v2 cells complete",
                   {(int(r["width"]), r["arm"], int(r["seed"])) for r in arows} ==
                   {(w, a, seed) for w in (14, 28) for a in ("coord0", "coord5", "readout_pair")
                    for seed in range(9911, 9919)}))
    bad = []
    for w in ("14", "28"):
        for a in ("coord0", "coord5", "readout_pair"):
            rs = [r for r in arows if r["width"] == w and r["arm"] == a]
            st = asum["summary"][w][a]
            if abs(float(np.median([float(r["test_max_nmse"]) for r in rs])) - st["median_test_max_nmse"]) > 1e-12 \
               or abs(float(np.median([float(r["val_max_nmse_final"]) for r in rs])) - st["median_val_max_nmse"]) > 1e-12:
                bad.append((w, a))
    checks.append(("align_v2 summary medians match runs.csv", not bad))
    checks.append(("align_v2 N28 readout_pair wins 6/8 and test median < coord0",
                   asum["summary"]["28"]["readout_pair"]["paired_test_wins_vs_coord0"] == 6 and
                   asum["summary"]["28"]["readout_pair"]["median_test_max_nmse"] <
                   asum["summary"]["28"]["coord0"]["median_test_max_nmse"]))
    checks.append(("align_v2 N14 readout_pair not better than coord0 (failed replication)",
                   asum["summary"]["14"]["readout_pair"]["median_test_max_nmse"] >=
                   asum["summary"]["14"]["coord0"]["median_test_max_nmse"]))
    checks.append(("align_v2 coord5 control comparable/better than readout_pair at N28",
                   asum["summary"]["28"]["coord5"]["median_test_max_nmse"] <=
                   asum["summary"]["28"]["readout_pair"]["median_test_max_nmse"]))
    checks.append(("align_v2 curves 48 runs x61 checkpoints finite",
                   len(acur) == 48 and all(len(c["curve"]) == 61 and
                                           all(np.isfinite(v[1]) for v in c["curve"])
                                           for c in acur)))
    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    print("token exact med oneshot/coord0/readout:",
          round(s["summary"]["oneshot"]["median_test_exact_acc"], 4),
          round(s["summary"]["time_coord0"]["median_test_exact_acc"], 4),
          round(s["summary"]["time_readout"]["median_test_exact_acc"], 4))
    print("align N28 test med coord0/coord5/readout:",
          round(asum["summary"]["28"]["coord0"]["median_test_max_nmse"], 6),
          round(asum["summary"]["28"]["coord5"]["median_test_max_nmse"], 6),
          round(asum["summary"]["28"]["readout_pair"]["median_test_max_nmse"], 6))


if __name__ == "__main__":
    main()
