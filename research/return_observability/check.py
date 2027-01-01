"""Paired directional checks fixed before the second synthetic draw."""
import argparse
import csv
from pathlib import Path

import numpy as np
from .experiment import MASKS, REPLICATION
from .witness import reference

# Require both inequalities in the same seed. The conditions concern the
# specified problem and budget, not a significance level or a population claim.
CHECKS = {
    "ordering": (("short_first", "t29_56", "long_first"),
                 ("long_first", "prefix", "short_first")),
    "coverage": (("anchor7", "prefix", "2357"), ("anchor7", "leak", "2357")),
    "alternating": (("alternate", "t29_56", "dense7"),
                    ("alternate", "prefix", "dense28")),
}
COLUMNS = ("prefix", "t29_56", "leak", "contrast")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, nargs="?",
                        default=Path(__file__).with_name("results.csv"))
    with parser.parse_args().csv_path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    blocks = [(0, 0.0, MASKS), (8, 0.0, REPLICATION), (8, 0.5, REPLICATION)]
    by_key = {(int(row["seed"]), row["mask"], float(row["feedback"])): row for row in rows}
    expected = {(i, m, g) for start, g, masks in blocks
                for i in range(start, start+8) for m in masks}
    if len(by_key) != len(rows) or set(by_key) != expected:
        raise ValueError("missing, extra or duplicate trials")
    for row in rows:
        if not all(np.isfinite(float(row[k])) and float(row[k]) >= 0
                   for k in (*COLUMNS, "t8_21", "interior_t8_21")):
            raise ValueError("invalid metric")
    # The same future loss can mean very different memory demands.
    p = np.linspace(0.125, 0.5, 128)
    for g in (0.0, 0.5):
        lo, hi = reference(1, np.array([[-1], [1]]), p, 56, feedback=g)
        gap = hi[:, 28:] - lo[:, 28:]
        relative_rms = np.sqrt(np.sum(gap**2) / (gap.shape[1] * np.sum(p**2)))
        print("teacher feedback", g, "future pair RMS / payload RMS", relative_rms)
    for start, g, masks in blocks:
        seeds = range(start, start+8)

        def values(mask, key):
            return np.array([float(by_key[i, mask, g][key]) for i in seeds])

        print("seeds", seeds, "feedback", g, *COLUMNS)
        for mask in masks:
            print(mask, *(f"{np.median(values(mask, k)):.5g}" for k in COLUMNS))
        for name, criteria in CHECKS.items():
            wins = np.logical_and.reduce([values(a, k) < values(b, k) for a, k, b in criteria])
            n = int(wins.sum())
            verdict = "PASS" if n >= 7 else "FAIL" if n <= 4 else "UNCERTAIN"
            print(name, n, "/ 8", verdict)


if __name__ == "__main__":
    main()
