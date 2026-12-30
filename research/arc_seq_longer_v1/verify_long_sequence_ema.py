"""Artifact/consistency checks for arc_long_seq_ema_v1 (+ raw replication)."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
TASKS = ("copy", "reverse", "swap_pairs")
WIDTHS = (56, 112, 224)
SEEDS = (301, 302, 303)


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    rows = list(csv.DictReader((HERE / "arc_long_seq_ema_v1_runs.csv").open(encoding="utf-8")))
    s = json.loads((HERE / "arc_long_seq_ema_v1_summary.json").read_text(encoding="utf-8"))
    curves = json.loads((HERE / "arc_long_seq_ema_v1_curves.json").read_text(encoding="utf-8"))
    checks.append(("L16 EMA rows 3*3*3=27", len(rows) == 27))
    checks.append(("L16 EMA matrix complete",
                   {(r["task"], int(r["width"]), int(r["seed"])) for r in rows}
                   == {(t, w, sd) for t in TASKS for w in WIDTHS for sd in SEEDS}))
    bad = []
    for r in rows:
        w = int(r["width"])
        if int(r["length"]) != 16 or int(r["horizon"]) != 18:
            bad.append((r["task"], w, r["seed"], "length"))
        if int(r["params"]) != w * w or int(r["mac_per_example"]) != 18 * w * w:
            bad.append((r["task"], w, r["seed"], "accounting"))
        for tag in ("raw", "ema099"):
            if r[f"{tag}_pass_test_exact_099"] != ("True" if float(r[f"{tag}_test_exact_acc"]) >= 0.99 else "False"):
                bad.append((r["task"], w, r["seed"], tag, "flag099"))
            if r[f"{tag}_pass_test_exact_100"] != ("True" if float(r[f"{tag}_test_exact_acc"]) == 1.0 else "False"):
                bad.append((r["task"], w, r["seed"], tag, "flag100"))
    checks.append(("L16 EMA protocol/accounting/flags consistent", not bad))
    bad = []
    for t in TASKS:
        for w in WIDTHS:
            rs = [r for r in rows if r["task"] == t and int(r["width"]) == w]
            st = s["summary"][t][str(w)]
            if len(rs) != 3 or st["n"] != 3:
                bad.append((t, w, "n"))
                continue
            for tag in ("raw", "ema099"):
                vals = [float(r[f"{tag}_test_exact_acc"]) for r in rs]
                mses = [float(r[f"{tag}_test_mse"]) for r in rs]
                c = st[tag]
                if (abs(c["median_test_exact_acc"] - float(np.median(vals))) > 1e-12
                        or abs(c["min_test"] - float(np.min(vals))) > 1e-12
                        or abs(c["median_test_mse"] - float(np.median(mses))) > 1e-12
                        or c["pass_test_exact_099"] != sum(r[f"{tag}_pass_test_exact_099"] == "True" for r in rs)
                        or c["pass_test_exact_100"] != sum(r[f"{tag}_pass_test_exact_100"] == "True" for r in rs)
                        or c["paired_wins_vs_raw"] != sum(float(r[f"{tag}_test_exact_acc"]) > float(r["raw_test_exact_acc"]) for r in rs)):
                    bad.append((t, w, tag))
    checks.append(("L16 EMA summary medians/passes/wins match runs.csv", not bad))
    checks.append(("L16 EMA curves 27x9 finite",
                   len(curves) == 27 and all(len(c["curve"]) == 9 and
                                              all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"])
                                              for c in curves)))
    # Determinism/replication: raw must reproduce committed arc_long_seq_v1 exactly.
    prior = list(csv.DictReader((HERE / "arc_long_seq_v1_runs.csv").open(encoding="utf-8")))
    pmap = {(r["task"], int(r["width"]), int(r["seed"])): r for r in prior}
    bad = []
    for r in rows:
        key = (r["task"], int(r["width"]), int(r["seed"]))
        p = pmap.get(key)
        if p is None:
            bad.append((key, "missing"))
            continue
        if (abs(float(r["raw_test_exact_acc"]) - float(p["test_exact_acc"])) > 1e-12 or
                abs(float(r["raw_test_mse"]) - float(p["test_mse"])) > 1e-12):
            bad.append((key, float(r["raw_test_exact_acc"]), float(p["test_exact_acc"])))
    checks.append(("L16 EMA-script raw trajectory exactly replicates committed long_seq_v1", not bad))
    # Result-level checks.
    checks.append(("EMA lowers median test MSE in all 9 task-width cells with 3/3 paired MSE wins in each",
                   all(s["summary"][t][str(w)]["ema099"]["median_test_mse"] <
                       s["summary"][t][str(w)]["raw"]["median_test_mse"] and
                       s["summary"][t][str(w)]["ema099"]["paired_mse_wins_vs_raw"] == 3
                       for t in TASKS for w in WIDTHS)))
    checks.append(("EMA never lowers median test exact accuracy (>= raw all 9 cells), and raises N224 copy exact-100 from 2/3 to 3/3",
                   all(s["summary"][t][str(w)]["ema099"]["median_test_exact_acc"] >=
                       s["summary"][t][str(w)]["raw"]["median_test_exact_acc"]
                       for t in TASKS for w in WIDTHS) and
                   s["summary"]["copy"]["224"]["raw"]["pass_test_exact_100"] == 2 and
                   s["summary"]["copy"]["224"]["ema099"]["pass_test_exact_100"] == 3))
    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    for t in TASKS:
        for w in WIDTHS:
            c = s["summary"][t][str(w)]
            print(f"{t:10s} N{w}: raw med={c['raw']['median_test_exact_acc']:.4f} "
                  f"100%={c['raw']['pass_test_exact_100']}/3 mse={c['raw']['median_test_mse']:.3g} | "
                  f"ema med={c['ema099']['median_test_exact_acc']:.4f} "
                  f"100%={c['ema099']['pass_test_exact_100']}/3 mse={c['ema099']['median_test_mse']:.3g} "
                  f"wins={c['ema099']['paired_wins_vs_raw']}")


if __name__ == "__main__":
    main()
