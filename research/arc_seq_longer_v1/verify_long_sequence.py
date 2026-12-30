"""Artifact and consistency checks for arc_long_sequence_v1 + 2+2L Transformer."""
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
TF_PM = {"56": (2822, 58112), "112": (12638, 226816), "224": (53526, 904192)}


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    rows = list(csv.DictReader((HERE / "arc_long_seq_v1_runs.csv").open(encoding="utf-8")))
    s = json.loads((HERE / "arc_long_seq_v1_summary.json").read_text(encoding="utf-8"))
    curves = json.loads((HERE / "arc_long_seq_v1_curves.json").read_text(encoding="utf-8"))
    checks.append(("long-sequence ARC rows 3*3*3=27", len(rows) == 27))
    checks.append(("long-sequence ARC matrix complete",
                   {(r["task"], int(r["width"]), int(r["seed"])) for r in rows}
                   == {(t, w, sd) for t in TASKS for w in WIDTHS for sd in SEEDS}))
    bad = []
    for r in rows:
        w = int(r["width"])
        if int(r["length"]) != 16 or int(r["horizon"]) != 18:
            bad.append((r["task"], w, r["seed"], "length_horizon"))
        if int(r["params"]) != w * w or int(r["mac_per_example"]) != 18 * w * w:
            bad.append((r["task"], w, r["seed"], "accounting"))
        if json.loads(r["input_slots"]) != [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 17]:
            bad.append((r["task"], w, r["seed"], "slots"))
        if r["pass_test_exact_099"] != ("True" if float(r["test_exact_acc"]) >= 0.99 else "False"):
            bad.append((r["task"], w, r["seed"], "flag"))
    checks.append(("long-sequence ARC protocol/accounting/slots/flags consistent", not bad))
    bad = []
    for t in TASKS:
        for w in WIDTHS:
            rs = [r for r in rows if r["task"] == t and int(r["width"]) == w]
            st = s["summary"][t][str(w)]
            if (len(rs) != 3 or st["n"] != 3
                    or st["pass_val_exact_099"] != sum(r["pass_val_exact_099"] == "True" for r in rs)
                    or st["pass_test_exact_099"] != sum(r["pass_test_exact_099"] == "True" for r in rs)
                    or st["pass_test_exact_100"] != sum(r["pass_test_exact_100"] == "True" for r in rs)
                    or abs(st["median_test_exact_acc"] - float(np.median([float(r["test_exact_acc"]) for r in rs]))) > 1e-12
                    or abs(st["median_test_mse"] - float(np.median([float(r["test_mse"]) for r in rs]))) > 1e-12):
                bad.append((t, w))
    checks.append(("long-sequence ARC summary medians/passes match runs.csv", not bad))
    checks.append(("long-sequence ARC curves 27x9 finite",
                   len(curves) == 27 and all(len(c["curve"]) == 9 and
                                              all(np.isfinite(v[1]) and np.isfinite(v[2]) and np.isfinite(v[3])
                                                  for v in c["curve"]) for c in curves)))

    trows = list(csv.DictReader((HERE / "arc_long_seq_tf2l_v1_runs.csv").open(encoding="utf-8")))
    ts = json.loads((HERE / "arc_long_seq_tf2l_v1_summary.json").read_text(encoding="utf-8"))
    tcur = json.loads((HERE / "arc_long_seq_tf2l_v1_curves.json").read_text(encoding="utf-8"))
    checks.append(("TF2L rows 3*3*3=27", len(trows) == 27))
    checks.append(("TF2L matrix complete",
                   {(r["scale"], r["task"], int(r["seed"])) for r in trows}
                   == {(str(w), t, sd) for w in WIDTHS for t in TASKS for sd in SEEDS}))
    bad = []
    for r in trows:
        p, mac = TF_PM[r["scale"]]
        if int(r["params"]) != p or int(r["mac_per_example"]) != mac:
            bad.append((r["scale"], r["task"], r["seed"], "accounting", int(r["params"]), int(r["mac_per_example"])))
        if int(r["layers_each"]) != 2 or int(r["length"]) != 16 or int(r["updates"]) != 2000:
            bad.append((r["scale"], r["task"], r["seed"], "protocol"))
    checks.append(("TF2L params/MAC/layers/length/updates match declared accounting", not bad))
    bad = []
    for w in WIDTHS:
        for t in TASKS:
            rs = [r for r in trows if int(r["scale"]) == w and r["task"] == t]
            st = ts["summary"][str(w)][t]
            if (len(rs) != 3 or st["n"] != 3
                    or st["pass_val_exact_099"] != sum(r["pass_val_exact_099"] == "True" for r in rs)
                    or st["pass_test_exact_099"] != sum(r["pass_test_exact_099"] == "True" for r in rs)
                    or st["pass_test_exact_100"] != sum(r["pass_test_exact_100"] == "True" for r in rs)
                    or abs(st["median_test_exact_acc"] - float(np.median([float(r["test_exact_acc"]) for r in rs]))) > 1e-12):
                bad.append((w, t))
    checks.append(("TF2L summary medians/passes match runs.csv", not bad))
    checks.append(("TF2L curves 27x9 finite",
                   len(tcur) == 27 and all(len(c["curve"]) == 9 and
                                            all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"])
                                            for c in tcur)))
    # Result-level checks.
    checks.append(("ARC L16 passes >=0.99 3/3 in all 9 task-width cells",
                   all(s["summary"][t][str(w)]["pass_test_exact_099"] == 3
                       for t in TASKS for w in WIDTHS)))
    checks.append(("ARC N56 exact-100% 0/3 per task; N112 3/3 per task; N224 copy 2/3 and reverse/swap 3/3",
                   all(s["summary"][t]["56"]["pass_test_exact_100"] == 0 for t in TASKS) and
                   all(s["summary"][t]["112"]["pass_test_exact_100"] == 3 for t in TASKS) and
                   s["summary"]["copy"]["224"]["pass_test_exact_100"] == 2 and
                   s["summary"]["reverse"]["224"]["pass_test_exact_100"] == 3 and
                   s["summary"]["swap_pairs"]["224"]["pass_test_exact_100"] == 3))
    checks.append(("TF2L scale56 fails >=0.99 3/3 on all three tasks (deeper tiny model underperforms ARC N56 at matched budget)",
                   all(ts["summary"]["56"][t]["pass_test_exact_099"] < 3 for t in TASKS)))
    checks.append(("TF2L scales112/224 pass >=0.99 3/3 on all tasks",
                   all(ts["summary"][str(w)][t]["pass_test_exact_099"] == 3
                       for w in (112, 224) for t in TASKS)))
    checks.append(("TF2L and ARC params within 11% and MAC within 3% at every scale",
                   all(abs(TF_PM[str(w)][0] / (w * w) - 1.0) <= 0.11 and
                       abs(TF_PM[str(w)][1] / (18 * w * w) - 1.0) <= 0.03
                       for w in WIDTHS)))
    checks.append(("matched-budget exact-100 summary: ARC N112 9/9 vs TF2L 8/9; N224 ARC 8/9 vs TF2L 9/9; N56 ARC 0/9 vs TF2L 3/9 exact-100 but pass>=0.99 ARC 9/9 vs TF2L 4/9",
                   sum(s["summary"][t]["112"]["pass_test_exact_100"] for t in TASKS) == 9 and
                   sum(ts["summary"]["112"][t]["pass_test_exact_100"] for t in TASKS) == 8 and
                   sum(s["summary"][t]["224"]["pass_test_exact_100"] for t in TASKS) == 8 and
                   sum(ts["summary"]["224"][t]["pass_test_exact_100"] for t in TASKS) == 9 and
                   sum(s["summary"][t]["56"]["pass_test_exact_099"] for t in TASKS) == 9 and
                   sum(ts["summary"]["56"][t]["pass_test_exact_099"] for t in TASKS) == 4))
    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    for t in TASKS:
        for w in WIDTHS:
            a = s["summary"][t][str(w)]
            b = ts["summary"][str(w)][t]
            print(f"{t:10s} N{w}: ARC pass099={a['pass_test_exact_099']}/3 pass100={a['pass_test_exact_100']}/3 "
                  f"med={a['median_test_exact_acc']:.4f} | TF2L pass099={b['pass_test_exact_099']}/3 "
                  f"pass100={b['pass_test_exact_100']}/3 med={b['median_test_exact_acc']:.4f} "
                  f"p={a['params']}/{b['params']} mac={a['mac_per_example']}/{b['mac_per_example']}")


if __name__ == "__main__":
    main()
