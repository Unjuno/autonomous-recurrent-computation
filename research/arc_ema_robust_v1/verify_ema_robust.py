"""Artifact and consistency checks for arc_ema_robust_v1."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
FAMILIES = ("polynomial", "nonpolynomial", "recurrent", "mixed")
WIDTHS = (56, 112, 224)
SEEDS = tuple(range(9701, 9709))
VARIANTS = ("raw", "ema099", "ema995", "swa")


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    rows = list(csv.DictReader((HERE / "arc_ema_robust_v1_runs.csv").open(encoding="utf-8")))
    s = json.loads((HERE / "arc_ema_robust_v1_summary.json").read_text(encoding="utf-8"))
    curves = json.loads((HERE / "arc_ema_robust_v1_curves.json").read_text(encoding="utf-8"))
    checks.append(("EMA robust rows 4*3*8=96", len(rows) == 96))
    checks.append(("EMA robust matrix complete",
                   {(r["family"], int(r["width"]), int(r["seed"])) for r in rows}
                   == {(f, w, sd) for f in FAMILIES for w in WIDTHS for sd in SEEDS}))
    bad = []
    for r in rows:
        w = int(r["width"])
        if int(r["params"]) != w * w or int(r["mac_per_example"]) != 6 * w * w:
            bad.append((r["family"], w, r["seed"], "accounting"))
        if json.loads(r["times_zero_based"]) != [1, 3, 5]:
            bad.append((r["family"], w, r["seed"], "times"))
        for v in VARIANTS:
            if r[f"{v}_pass_test_001"] != ("True" if float(r[f"{v}_test_max_nmse"]) <= 0.01 else "False"):
                bad.append((r["family"], w, r["seed"], v, "flag"))
    checks.append(("EMA robust params/MAC/times/flags consistent", not bad))
    bad = []
    for f in FAMILIES:
        for w in WIDTHS:
            rs = [r for r in rows if r["family"] == f and int(r["width"]) == w]
            st = s["summary"][f][str(w)]
            if len(rs) != 8 or st["n"] != 8:
                bad.append((f, w, "n"))
                continue
            for v in VARIANTS:
                vals = [float(r[f"{v}_test_max_nmse"]) for r in rs]
                c = st[v]
                if (abs(c["median_test_max_nmse"] - float(np.median(vals))) > 1e-12
                        or abs(c["min_test"] - float(np.min(vals))) > 1e-12
                        or abs(c["max_test"] - float(np.max(vals))) > 1e-12
                        or c["pass_test_001"] != sum(r[f"{v}_pass_test_001"] == "True" for r in rs)
                        or c["paired_wins_vs_raw"] != sum(float(r[f"{v}_test_max_nmse"]) < float(r["raw_test_max_nmse"]) for r in rs)):
                    bad.append((f, w, v))
    checks.append(("EMA robust summary medians/wins/passes match runs.csv", not bad))
    checks.append(("EMA robust curves 96x7 finite both raw/ema099",
                   len(curves) == 96 and all(len(c["raw_curve"]) == 7 and len(c["ema099_curve"]) == 7 and
                                              all(np.isfinite(v[1]) for v in c["raw_curve"]) and
                                              all(np.isfinite(v[1]) for v in c["ema099_curve"])
                                              for c in curves)))
    # Result-level checks.
    passing = ("polynomial", "recurrent", "mixed")
    checks.append(("polynomial/recurrent/mixed raw and ema099 pass 8/8 at all three widths",
                   all(s["summary"][f][str(w)][v]["pass_test_001"] == 8
                       for f in passing for w in WIDTHS for v in ("raw", "ema099"))))
    checks.append(("nonpolynomial fails majority at every width (8-seed negative preserved)",
                   all(s["summary"]["nonpolynomial"][str(w)][v]["pass_test_001"] <= 4
                       and s["summary"]["nonpolynomial"][str(w)][v]["median_test_max_nmse"] > 0.01
                       for w in WIDTHS for v in ("raw", "ema099"))))
    checks.append(("ema099 median test NMSE < raw in all 9 passing-family-width cells",
                   all(s["summary"][f][str(w)]["ema099"]["median_test_max_nmse"] <
                       s["summary"][f][str(w)]["raw"]["median_test_max_nmse"]
                       for f in passing for w in WIDTHS)))
    checks.append(("ema099 paired wins >=7/8 in all 9 passing-family-width cells",
                   all(s["summary"][f][str(w)]["ema099"]["paired_wins_vs_raw"] >= 7
                       for f in passing for w in WIDTHS)))
    checks.append(("ema099 median >=10% lower than raw on all six polynomial/mixed width cells",
                   all(s["summary"][f][str(w)]["ema099"]["median_test_max_nmse"] <=
                       0.9 * s["summary"][f][str(w)]["raw"]["median_test_max_nmse"]
                       for f in ("polynomial", "mixed") for w in WIDTHS)))
    checks.append(("ema099 median < ema995 and < swa in all 12 family-width cells",
                   all(s["summary"][f][str(w)]["ema099"]["median_test_max_nmse"] <
                       s["summary"][f][str(w)]["ema995"]["median_test_max_nmse"] and
                       s["summary"][f][str(w)]["ema099"]["median_test_max_nmse"] <
                       s["summary"][f][str(w)]["swa"]["median_test_max_nmse"]
                       for f in FAMILIES for w in WIDTHS)))
    checks.append(("nonpolynomial pass counts not improved by ema099 at any width",
                   all(s["summary"]["nonpolynomial"][str(w)]["ema099"]["pass_test_001"] ==
                       s["summary"]["nonpolynomial"][str(w)]["raw"]["pass_test_001"]
                       for w in WIDTHS)))
    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    for f in FAMILIES:
        for w in WIDTHS:
            st = s["summary"][f][str(w)]
            print(f"{f:14s} N{w}: " + " ".join(
                f"{v} med={st[v]['median_test_max_nmse']:.4g} pass={st[v]['pass_test_001']}/8 wins={st[v]['paired_wins_vs_raw']}"
                for v in VARIANTS))


if __name__ == "__main__":
    main()
