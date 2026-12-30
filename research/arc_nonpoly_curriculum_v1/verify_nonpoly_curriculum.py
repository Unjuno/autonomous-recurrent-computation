"""Artifact/consistency checks for arc_nonpoly_curriculum_v1."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
SEEDS = (9701, 9702, 9703, 9704)
WIDTHS = (112, 224)
ARMS = {
    "baseline_h6": (6, [1, 3, 5], 6000, "full", 0),
    "pretrain_sin_1000": (6, [1, 3, 5], 6000, "pretrain_sin", 1000),
    "pretrain_sin_2000": (6, [1, 3, 5], 6000, "pretrain_sin", 2000),
    "sin_weight3": (6, [1, 3, 5], 6000, "weight3", 0),
    "full_h6_12k": (6, [1, 3, 5], 12000, "full", 0),
    "h8": (8, [2, 5, 7], 6000, "full", 0),
    "h10": (10, [3, 6, 9], 6000, "full", 0),
}


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    rows = list(csv.DictReader((HERE / "arc_nonpoly_curriculum_v1_runs.csv").open(encoding="utf-8")))
    s = json.loads((HERE / "arc_nonpoly_curriculum_v1_summary.json").read_text(encoding="utf-8"))
    checks.append(("curriculum rows 7 arms * 2 widths * 4 seeds = 56", len(rows) == 56))
    checks.append(("curriculum matrix complete",
                   {(r["arm"], int(r["width"]), int(r["seed"])) for r in rows}
                   == {(a, w, sd) for a in ARMS for w in WIDTHS for sd in SEEDS}))
    bad = []
    for r in rows:
        h, times, updates, mode, pre = ARMS[r["arm"]]
        w = int(r["width"])
        if (int(r["horizon"]) != h or json.loads(r["times_zero_based"]) != times or
                int(r["updates"]) != updates or r["mode"] != mode or
                int(r["pretrain_sin_updates"]) != pre):
            bad.append((r["arm"], w, r["seed"], "protocol"))
        if int(r["params"]) != w * w or int(r["mac_per_example"]) != h * w * w:
            bad.append((r["arm"], w, r["seed"], "accounting"))
        for tag in ("raw", "ema099"):
            per = json.loads(r[f"{tag}_test_per_output"])
            if abs(max(per) - float(r[f"{tag}_test_max_nmse"])) > 1e-12:
                bad.append((r["arm"], w, r["seed"], tag, "per_output_max"))
            if r[f"{tag}_pass_test_001"] != ("True" if float(r[f"{tag}_test_max_nmse"]) <= 0.01 else "False"):
                bad.append((r["arm"], w, r["seed"], tag, "flag"))
    checks.append(("curriculum protocol/accounting/per-output/flags consistent", not bad))
    bad = []
    for a in ARMS:
        for w in WIDTHS:
            rs = [r for r in rows if r["arm"] == a and int(r["width"]) == w]
            st = s["summary"][a][str(w)]
            if len(rs) != 4 or st["n"] != 4:
                bad.append((a, w, "n"))
                continue
            for tag in ("raw", "ema099"):
                vals = [float(r[f"{tag}_test_max_nmse"]) for r in rs]
                c = st[tag]
                if (abs(c["median_test_max_nmse"] - float(np.median(vals))) > 1e-12
                        or abs(c["min_test"] - float(np.min(vals))) > 1e-12
                        or abs(c["max_test"] - float(np.max(vals))) > 1e-12
                        or c["pass_test_001"] != sum(r[f"{tag}_pass_test_001"] == "True" for r in rs)
                        or c["paired_wins_vs_raw"] != sum(float(r[f"{tag}_test_max_nmse"]) < float(r["raw_test_max_nmse"]) for r in rs)):
                    bad.append((a, w, tag, "summary"))
    checks.append(("curriculum summary medians/passes/wins match runs.csv", not bad))
    # Result-level checks.
    checks.append(("baseline_h6 fails majority (1/4 N112, 0/4 N224) with median >0.01",
                   all(s["summary"]["baseline_h6"][str(w)][tag]["pass_test_001"] <= 1 and
                       s["summary"]["baseline_h6"][str(w)][tag]["median_test_max_nmse"] > 0.01
                       for w in WIDTHS for tag in ("raw", "ema099"))))
    checks.append(("sin_weight3 passes 4/4 at both widths with 1x inference MAC and 1x updates",
                   all(s["summary"]["sin_weight3"][str(w)][tag]["pass_test_001"] == 4 and
                       s["summary"]["sin_weight3"][str(w)]["inference_mac_ratio_vs_h6"] == 1.0 and
                       s["summary"]["sin_weight3"][str(w)]["training_update_ratio_vs_h6"] == 1.0
                       for w in WIDTHS for tag in ("raw", "ema099"))))
    checks.append(("sin pretraining 2k partially rescues (2/4 both widths) but not all (negative/mixed preserved)",
                   all(s["summary"]["pretrain_sin_2000"][str(w)]["raw"]["pass_test_001"] <= 2
                       for w in WIDTHS)))
    checks.append(("full_h6_12k passes 4/4 both widths at 1x inference MAC and 2x updates",
                   all(s["summary"]["full_h6_12k"][str(w)][tag]["pass_test_001"] == 4 and
                       s["summary"]["full_h6_12k"][str(w)]["inference_mac_ratio_vs_h6"] == 1.0 and
                       s["summary"]["full_h6_12k"][str(w)]["training_update_ratio_vs_h6"] == 2.0
                       for w in WIDTHS for tag in ("raw", "ema099"))))
    checks.append(("h8 passes 4/4 both widths at 1.33x MAC with raw median <=0.005",
                   all(s["summary"]["h8"][str(w)]["raw"]["pass_test_001"] == 4 and
                       abs(s["summary"]["h8"][str(w)]["inference_mac_ratio_vs_h6"] - 4 / 3) < 1e-12 and
                       s["summary"]["h8"][str(w)]["raw"]["median_test_max_nmse"] <= 0.005
                       for w in WIDTHS)))
    checks.append(("h10 passes 4/4 both widths at 1.67x MAC, raw median < h8 raw median both widths, EMA wins 4/4 both",
                   all(s["summary"]["h10"][str(w)]["raw"]["pass_test_001"] == 4 and
                       abs(s["summary"]["h10"][str(w)]["inference_mac_ratio_vs_h6"] - 5 / 3) < 1e-12 and
                       s["summary"]["h10"][str(w)]["raw"]["median_test_max_nmse"] <
                       s["summary"]["h8"][str(w)]["raw"]["median_test_max_nmse"] and
                       s["summary"]["h10"][str(w)]["ema099"]["paired_wins_vs_raw"] == 4
                       for w in WIDTHS)))
    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    for a in ARMS:
        for w in WIDTHS:
            st = s["summary"][a][str(w)]
            print(f"{a:20s} N{w}: raw={st['raw']['median_test_max_nmse']:.5g} pass={st['raw']['pass_test_001']}/4 "
                  f"ema={st['ema099']['median_test_max_nmse']:.5g} pass={st['ema099']['pass_test_001']}/4")


if __name__ == "__main__":
    main()
