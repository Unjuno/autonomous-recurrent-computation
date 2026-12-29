"""Independent consistency checks for the input-side IO time-evolution pilot."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    rows = list(csv.DictReader(open(HERE / "io_time_v1_runs.csv", encoding="utf-8")))
    summary = json.load(open(HERE / "io_time_v1_summary.json", encoding="utf-8"))
    checks = []
    clamps = [0, 1, 2, 4, 6]
    seeds = list(range(9701, 9709))
    checks.append(("rows count 5x8", len(rows) == 40))
    checks.append(("all clamps/seeds present",
                   {(int(r["clamp_steps"]), int(r["seed"])) for r in rows}
                   == {(d, s) for d in clamps for s in seeds}))
    checks.append(("all D0 gradient check exact 0",
                   all(float(r["grad_check_D0_max_diff"]) == 0.0
                       for r in rows if int(r["clamp_steps"]) == 0)))
    checks.append(("all runs pass test<=0.01",
                   all(float(r["test_max_nmse"]) <= 0.01 for r in rows)))
    checks.append(("same width/horizon/updates/lr",
                   all(int(r["width"]) == 28 and int(r["horizon"]) == 8
                       and int(r["updates"]) == 6000 and float(r["lr"]) == 0.003
                       for r in rows)))
    # recompute summary medians
    bad = []
    for d in clamps:
        rs = [r for r in rows if int(r["clamp_steps"]) == d]
        s = summary["summary"][f"D{d}"]
        med_val = float(np.median([float(r["val_max_nmse_final"]) for r in rs]))
        med_test = float(np.median([float(r["test_max_nmse"]) for r in rs]))
        if abs(med_val - s["median_val_max_nmse"]) > 1e-12 or \
           abs(med_test - s["median_test_max_nmse"]) > 1e-12:
            bad.append(f"D{d}")
    checks.append(("summary medians match runs.csv", not bad))
    # primary pilot ordering check: D6 and D4 below D0 median test error
    s0 = summary["summary"]["D0"]["median_test_max_nmse"]
    s4 = summary["summary"]["D4"]["median_test_max_nmse"]
    s6 = summary["summary"]["D6"]["median_test_max_nmse"]
    checks.append(("D4/D6 median test < D0 baseline", s4 < s0 and s6 < s0))
    bad = [name for name, ok in checks if not ok]
    for name, ok in checks:
        print(("PASS" if ok else "FAIL"), name)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    print(f"pilot summary: D0={s0:.6f} D4={s4:.6f} D6={s6:.6f}")


if __name__ == "__main__":
    main()
