"""Artifact and consistency checks for arc_sequence_scale_v1 + Transformer baseline."""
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
LENGTHS = (6, 10)
WIDTHS = (28, 56, 112)
SEEDS = (201, 202, 203)
SCALES = (56, 112)
TF_PM = {
    ("56", 6): (3510, 20304), ("56", 10): (3606, 36720),
    ("112", 6): (12774, 75168), ("112", 10): (12966, 131040),
}


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    rows = list(csv.DictReader((HERE / "arc_seq_scale_v1_runs.csv").open(encoding="utf-8")))
    s = json.loads((HERE / "arc_seq_scale_v1_summary.json").read_text(encoding="utf-8"))
    curves = json.loads((HERE / "arc_seq_scale_v1_curves.json").read_text(encoding="utf-8"))
    checks.append(("ARC sequence rows 3*2*3*3=54", len(rows) == 54))
    checks.append(("ARC sequence matrix complete",
                   {(r["task"], int(r["length"]), int(r["width"]), int(r["seed"])) for r in rows}
                   == {(t, L, w, sd) for t in TASKS for L in LENGTHS
                       for w in WIDTHS for sd in SEEDS}))
    bad = []
    for r in rows:
        L, w = int(r["length"]), int(r["width"])
        if int(r["params"]) != w * w or int(r["mac_per_example"]) != (L + 2) * w * w:
            bad.append((r["task"], L, w, r["seed"], "accounting"))
        if r["pass_val_exact_099"] != ("True" if float(r["val_exact_acc"]) >= 0.99 else "False"):
            bad.append((r["task"], L, w, r["seed"], "val_flag"))
        if r["pass_test_exact_099"] != ("True" if float(r["test_exact_acc"]) >= 0.99 else "False"):
            bad.append((r["task"], L, w, r["seed"], "test_flag"))
    checks.append(("ARC sequence params=N^2 MAC=(L+2)N^2 and flags consistent", not bad))
    bad = []
    for t in TASKS:
        for L in LENGTHS:
            for w in WIDTHS:
                rs = [r for r in rows if r["task"] == t and int(r["length"]) == L and int(r["width"]) == w]
                st = s["summary"][t][str(L)][str(w)]
                if (st["n"] != 3
                        or st["pass_val_exact_099"] != sum(r["pass_val_exact_099"] == "True" for r in rs)
                        or st["pass_test_exact_099"] != sum(r["pass_test_exact_099"] == "True" for r in rs)
                        or st["pass_test_exact_100"] != sum(r["pass_test_exact_100"] == "True" for r in rs)
                        or abs(st["median_test_exact_acc"] - float(np.median([float(r["test_exact_acc"]) for r in rs]))) > 1e-12
                        or abs(st["min_test_exact_acc"] - float(np.min([float(r["test_exact_acc"]) for r in rs]))) > 1e-12
                        or abs(st["median_test_mse"] - float(np.median([float(r["test_mse"]) for r in rs]))) > 1e-12):
                    bad.append((t, L, w))
    checks.append(("ARC sequence summary medians/passes match runs.csv", not bad))
    checks.append(("ARC sequence curves 54x9 finite",
                   len(curves) == 54 and all(len(c["curve"]) == 9 and
                                              all(np.isfinite(v[1]) and np.isfinite(v[2]) and np.isfinite(v[3])
                                                  for v in c["curve"]) for c in curves)))

    trows = list(csv.DictReader((HERE / "arc_seq_tf_v1_runs.csv").open(encoding="utf-8")))
    ts = json.loads((HERE / "arc_seq_tf_v1_summary.json").read_text(encoding="utf-8"))
    tcur = json.loads((HERE / "arc_seq_tf_v1_curves.json").read_text(encoding="utf-8"))
    checks.append(("Transformer sequence rows 2*3*2*3=36", len(trows) == 36))
    checks.append(("Transformer sequence matrix complete",
                   {(r["scale"], r["task"], int(r["length"]), int(r["seed"])) for r in trows}
                   == {(str(sc), t, L, sd) for sc in SCALES for t in TASKS
                       for L in LENGTHS for sd in SEEDS}))
    bad = []
    for r in trows:
        key = (r["scale"], int(r["length"]))
        p, mac = TF_PM[key]
        if int(r["params"]) != p or int(r["mac_per_example"]) != mac:
            bad.append((key, r["task"], r["seed"], int(r["params"]), int(r["mac_per_example"])))
    checks.append(("Transformer params/MAC match declared analytic accounting", not bad))
    bad = []
    for sc in SCALES:
        for t in TASKS:
            for L in LENGTHS:
                rs = [r for r in trows if r["scale"] == str(sc) and r["task"] == t and int(r["length"]) == L]
                st = ts["summary"][str(sc)][t][str(L)]
                if (len(rs) != 3 or st["n"] != 3
                        or st["pass_val_exact_099"] != sum(r["pass_val_exact_099"] == "True" for r in rs)
                        or st["pass_test_exact_099"] != sum(r["pass_test_exact_099"] == "True" for r in rs)
                        or abs(st["median_test_exact_acc"] - float(np.median([float(r["test_exact_acc"]) for r in rs]))) > 1e-12
                        or abs(st["median_test_ce"] - float(np.median([float(r["test_ce"]) for r in rs]))) > 1e-12):
                    bad.append((sc, t, L))
    checks.append(("Transformer summary medians/passes match runs.csv", not bad))
    checks.append(("Transformer curves 36x9 finite",
                   len(tcur) == 36 and all(len(c["curve"]) == 9 and
                                            all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"])
                                            for c in tcur)))
    # Result-level checks.
    checks.append(("Transformer passes exact-100% 3/3 in all 12 task/length/scale cells",
                   all(ts["summary"][str(sc)][t][str(L)]["pass_test_exact_100"] == 3
                       for sc in SCALES for t in TASKS for L in LENGTHS)))
    checks.append(("ARC N112 passes exact-100% 3/3 in all 6 task/length cells",
                   all(s["summary"][t][str(L)]["112"]["pass_test_exact_100"] == 3
                       for t in TASKS for L in LENGTHS)))
    checks.append(("ARC N56 passes >=0.99 3/3 everywhere and exact-100% 17/18 seeds",
                   all(s["summary"][t][str(L)]["56"]["pass_test_exact_099"] == 3
                       for t in TASKS for L in LENGTHS) and
                   sum(s["summary"][t][str(L)]["56"]["pass_test_exact_100"]
                       for t in TASKS for L in LENGTHS) == 17))
    checks.append(("ARC N28 passes >=0.99 18/18 L6 seeds but only 6/9 L10 seeds (longer-horizon width gap)",
                   all(s["summary"][t]["6"]["28"]["pass_test_exact_099"] == 3 for t in TASKS) and
                   sum(s["summary"][t]["10"]["28"]["pass_test_exact_099"] for t in TASKS) == 6))
    checks.append(("compact Transformer uses fewer MAC and more params than matched ARC N56/N112 in all 12 cells",
                   all(ts["summary"][str(sc)][t][str(L)]["mac_per_example"] <
                       s["summary"][t][str(L)][str(sc)]["mac_per_example"] and
                       ts["summary"][str(sc)][t][str(L)]["params"] >
                       s["summary"][t][str(L)][str(sc)]["params"]
                       for sc in SCALES for t in TASKS for L in LENGTHS)))
    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    for t in TASKS:
        for L in LENGTHS:
            for w in WIDTHS:
                a = s["summary"][t][str(L)][str(w)]
                print(f"ARC {t:10s} L{L} N{w}: pass099 {a['pass_test_exact_099']}/3 "
                      f"pass100 {a['pass_test_exact_100']}/3 med_exact={a['median_test_exact_acc']:.4f} "
                      f"med_mse={a['median_test_mse']:.4g} p={a['params']} mac={a['mac_per_example']}")
            for sc in SCALES:
                b = ts["summary"][str(sc)][t][str(L)]
                print(f"TF  {t:10s} L{L} N{sc}: pass099 {b['pass_test_exact_099']}/3 "
                      f"pass100 {b['pass_test_exact_100']}/3 med_exact={b['median_test_exact_acc']:.4f} "
                      f"med_ce={b['median_test_ce']:.4g} p={b['params']} mac={b['mac_per_example']}")


if __name__ == "__main__":
    main()
