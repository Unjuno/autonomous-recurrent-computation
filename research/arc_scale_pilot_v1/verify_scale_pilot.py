"""Artifact and consistency checks for arc_scale_pilot_v1 + baselines_scale_v2."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
EXPECTED_MODELS = ("LT", "LT_PARAM", "RNN_TANH", "RNN_TANH_FIXED", "GRU", "MLP")
EXPECTED_PM = {
    "ARC_N28": (784, 12544),
    "ARC_N56": (3136, 50176),
    "ARC_N112": (12544, 200704),
    "LT_N56": (1107, 47304),
    "LT_N112": (4422, 199746),
    "LT_PARAM_N56": (3134, 140562),
    "LT_PARAM_N112": (12532, 580860),
    "RNN_TANH_N56": (3193, 50344),
    "RNN_TANH_N112": (12657, 201040),
    "RNN_TANH_FIXED_N56": (3136, 50176),
    "RNN_TANH_FIXED_N112": (12544, 200704),
    "GRU_N56": (3181, 43560),
    "GRU_N112": (12525, 185256),
    "MLP_N56": (3139, 2688),
    "MLP_N112": (12547, 10752),
}
GROUPS = ("common_long", "heterogeneous_long")


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    checks = []
    # Frozen core hash.
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    arows = list(csv.DictReader((HERE / "arc_scale_v1_runs.csv").open(encoding="utf-8")))
    asum = json.loads((HERE / "arc_scale_v1_summary.json").read_text(encoding="utf-8"))
    acur = json.loads((HERE / "arc_scale_v1_curves.json").read_text(encoding="utf-8"))
    checks.append(("ARC scale rows 2*3*3=18", len(arows) == 18))
    checks.append(("ARC scale matrix complete",
                   {(r["group"], int(r["width"]), int(r["seed"])) for r in arows}
                   == {(g, w, s) for g in GROUPS for w in (28, 56, 112)
                       for s in (9801, 9802, 9803)}))
    checks.append(("ARC scale metadata horizon16/times[3,7,11]/updates6000",
                   all(int(r["horizon"]) == 16 and int(r["updates"]) == 6000 and
                       json.loads(r["test_nmse_per_time"]) and
                       len(json.loads(r["test_nmse_per_time"])) == 3 for r in arows)
                   and asum["times_zero_based"] == [3, 7, 11]))
    bad = []
    for r in arows:
        w = int(r["width"])
        if int(r["params"]) != w * w or int(r["mac_per_example"]) != 16 * w * w:
            bad.append((r["group"], w, r["seed"], "accounting"))
        if r["pass_val_001"] != ("True" if float(r["val_max_nmse_final"]) <= 0.01 else "False"):
            bad.append((r["group"], w, r["seed"], "val_pass_flag"))
        if r["pass_test_001"] != ("True" if float(r["test_max_nmse"]) <= 0.01 else "False"):
            bad.append((r["group"], w, r["seed"], "test_pass_flag"))
    checks.append(("ARC scale params=width^2 MAC=16*width^2 and pass flags consistent", not bad))
    bad = []
    for g in GROUPS:
        for w in (28, 56, 112):
            rs = [r for r in arows if r["group"] == g and int(r["width"]) == w]
            st = asum["summary"][g][str(w)]
            if (st["n"] != 3 or st["pass_val_001"] != sum(r["pass_val_001"] == "True" for r in rs)
                    or st["pass_test_001"] != sum(r["pass_test_001"] == "True" for r in rs)
                    or abs(st["median_val_max_nmse"] - float(np.median([float(r["val_max_nmse_final"]) for r in rs]))) > 1e-15
                    or abs(st["median_test_max_nmse"] - float(np.median([float(r["test_max_nmse"]) for r in rs]))) > 1e-15):
                bad.append((g, w))
    checks.append(("ARC scale summary medians/passes match runs.csv", not bad))
    checks.append(("ARC scale test pass 3/3 in all six group-width cells",
                   all(asum["summary"][g][str(w)]["pass_test_001"] == 3
                       for g in GROUPS for w in (28, 56, 112))))
    checks.append(("ARC scale curves 18x7 finite",
                   len(acur) == 18 and all(len(c["curve"]) == 7 and
                                            all(np.isfinite(v[1]) for v in c["curve"])
                                            for c in acur)))

    brows = list(csv.DictReader((HERE / "arc_baselines_scale_v2_runs.csv").open(encoding="utf-8")))
    bsum = json.loads((HERE / "arc_baselines_scale_v2_summary.json").read_text(encoding="utf-8"))
    bcur = json.loads((HERE / "arc_baselines_scale_v2_curves.json").read_text(encoding="utf-8"))
    checks.append(("baseline rows 6*2*2*3=72", len(brows) == 72))
    checks.append(("baseline matrix complete",
                   {(r["baseline"], int(r["scale"]), r["group"], int(r["seed"])) for r in brows}
                   == {(m, sc, g, s) for m in EXPECTED_MODELS for sc in (56, 112)
                       for g in GROUPS for s in (9801, 9802, 9803)}))
    bad = []
    for r in brows:
        model = r["model"]
        p, mac = EXPECTED_PM[model]
        if int(r["params"]) != p or int(r["mac_per_example"]) != mac:
            bad.append((model, r["group"], r["seed"], "params_mac", int(r["params"]), int(r["mac_per_example"])))
    checks.append(("baseline params/MAC match declared analytic accounting", not bad))
    bad = []
    for m in EXPECTED_MODELS:
        for sc in (56, 112):
            for g in GROUPS:
                model = f"{m}_N{sc}"
                rs = [r for r in brows if r["model"] == model and r["group"] == g]
                st = bsum["summary"][model][g]
                if (len(rs) != 3 or st["n"] != 3
                        or st["pass_val_001"] != sum(r["pass_val_001"] == "True" for r in rs)
                        or st["pass_test_001"] != sum(r["pass_test_001"] == "True" for r in rs)
                        or abs(st["median_val_max_nmse"] - float(np.median([float(r["val_max_nmse_final"]) for r in rs]))) > 1e-12
                        or abs(st["median_test_max_nmse"] - float(np.median([float(r["test_max_nmse"]) for r in rs]))) > 1e-12):
                    bad.append((model, g))
    checks.append(("baseline summary medians/passes match runs.csv", not bad))
    checks.append(("baseline curves 72x13 finite",
                   len(bcur) == 72 and all(len(c["curve"]) == 13 and
                                            all(np.isfinite(v[1]) for v in c["curve"])
                                            for c in bcur)))
    # ARC summary rows included in baseline summary should exactly match ARC scale summary.
    bad = []
    for w in (56, 112):
        for g in GROUPS:
            a = asum["summary"][g][str(w)]
            b = bsum["summary"][f"ARC_N{w}"][g]
            if (b["params"] != a["params"] or b["mac_per_example"] != a["mac_per_example"]
                    or b["pass_test_001"] != a["pass_test_001"]
                    or abs(b["median_test_max_nmse"] - a["median_test_max_nmse"]) > 1e-15):
                bad.append((w, g))
    checks.append(("baseline summary ARC_N56/N112 rows match arc_scale_v1 summary", not bad))

    # Result-level checks (preserved positives and negatives).
    for g in GROUPS:
        for w in (56, 112):
            a = bsum["summary"][f"ARC_N{w}"][g]
            checks.append((f"ARC N{w} median test < GRU/LT/LT_PARAM/MLP on {g}",
                           all(a["median_test_max_nmse"] < bsum["summary"][f"{m}_N{w}"][g]["median_test_max_nmse"]
                               for m in ("GRU", "LT", "LT_PARAM", "MLP"))))
            checks.append((f"ARC N{w} test pass >= all baselines on {g}",
                           all(a["pass_test_001"] >= bsum["summary"][f"{m}_N{w}"][g]["pass_test_001"]
                               for m in ("GRU", "LT", "LT_PARAM", "MLP"))))
    checks.append(("GRU passes 3/3 all cells (strong conventional baseline)",
                   all(bsum["summary"][f"GRU_N{w}"][g]["pass_test_001"] == 3
                       for w in (56, 112) for g in GROUPS)))
    checks.append(("direct MLP passes common 3/3 but fails heterogeneous 0/3 at both widths",
                   all(bsum["summary"][f"MLP_N{w}"]["common_long"]["pass_test_001"] == 3 and
                       bsum["summary"][f"MLP_N{w}"]["heterogeneous_long"]["pass_test_001"] == 0
                       for w in (56, 112))))
    checks.append(("RNN_TANH and RNN_TANH_FIXED fail 0/3 all cells (negative preserved)",
                   all(bsum["summary"][f"{m}_N{w}"][g]["pass_test_001"] == 0
                       for m in ("RNN_TANH", "RNN_TANH_FIXED")
                       for w in (56, 112) for g in GROUPS)))
    checks.append(("MLP same params but ~18.7x fewer MAC than ARC (accounting check)",
                   all(bsum["summary"][f"MLP_N{w}"][g]["mac_per_example"] * 18.65 <
                       bsum["summary"][f"ARC_N{w}"][g]["mac_per_example"] for w in (56, 112)
                       for g in GROUPS)))

    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    # Compact printout for reporting.
    for g in GROUPS:
        print("GROUP", g)
        for model in ["ARC_N56", "ARC_N112"] + [f"{m}_N{sc}" for m in EXPECTED_MODELS for sc in (56, 112)]:
            st = bsum["summary"][model][g]
            print(f"  {model:22s} p={st['params']:5d} mac={st['mac_per_example']:6d} "
                  f"pass={st['pass_test_001']}/3 med_test={st['median_test_max_nmse']:.6g} "
                  f"gate01={st['gate_01_median']}")


if __name__ == "__main__":
    main()
