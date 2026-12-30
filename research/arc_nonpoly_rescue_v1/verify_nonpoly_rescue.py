"""Artifact and consistency checks for arc_nonpoly_rescue_v1."""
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
CONFIGS = {
    "sin_h6_w112": (112, 6, [1], "sin", 6000),
    "sin_h6_w224": (224, 6, [1], "sin", 6000),
    "sin_h12_w112": (112, 12, [11], "sin", 6000),
    "sin_h12_w224": (224, 12, [11], "sin", 6000),
    "nonpoly_h12_w112": (112, 12, [3, 7, 11], "nonpoly", 6000),
    "nonpoly_h12_w224": (224, 12, [3, 7, 11], "nonpoly", 6000),
    "sin_last_w112": (112, 6, [1, 3, 5], "sin_last", 6000),
    "sin_last_w224": (224, 6, [1, 3, 5], "sin_last", 6000),
    "sin_h6_12k_w112": (112, 6, [1], "sin", 12000),
}


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    rows = list(csv.DictReader((HERE / "arc_nonpoly_rescue_v1_runs.csv").open(encoding="utf-8")))
    s = json.loads((HERE / "arc_nonpoly_rescue_v1_summary.json").read_text(encoding="utf-8"))
    checks.append(("rescue rows 9 configs * 4 seeds = 36", len(rows) == 36))
    checks.append(("rescue config-seed matrix complete",
                   {(r["config"], int(r["seed"])) for r in rows}
                   == {(c, sd) for c in CONFIGS for sd in SEEDS}))
    bad = []
    for r in rows:
        w, h, times, kind, updates = CONFIGS[r["config"]]
        if (int(r["width"]) != w or int(r["horizon"]) != h or
                json.loads(r["times_zero_based"]) != times or r["kind"] != kind or
                int(r["updates"]) != updates):
            bad.append((r["config"], r["seed"], "protocol"))
        if int(r["params"]) != w * w or int(r["mac_per_example"]) != h * w * w:
            bad.append((r["config"], r["seed"], "accounting"))
        for tag in ("raw", "ema099"):
            if r[f"{tag}_pass_test_001"] != ("True" if float(r[f"{tag}_test_max_nmse"]) <= 0.01 else "False"):
                bad.append((r["config"], r["seed"], tag, "flag"))
            per = json.loads(r[f"{tag}_test_per_output"])
            if abs(max(per) - float(r[f"{tag}_test_max_nmse"])) > 1e-12:
                bad.append((r["config"], r["seed"], tag, "per_output_max"))
    checks.append(("rescue protocol/accounting/flags/per-output max consistent", not bad))
    bad = []
    for cfg, (w, h, times, kind, updates) in CONFIGS.items():
        rs = [r for r in rows if r["config"] == cfg]
        st = s["summary"][cfg]
        if len(rs) != 4 or st["n"] != 4 or st["width"] != w or st["horizon"] != h or st["updates"] != updates:
            bad.append((cfg, "n/protocol"))
            continue
        for tag in ("raw", "ema099"):
            vals = [float(r[f"{tag}_test_max_nmse"]) for r in rs]
            c = st[tag]
            if (abs(c["median_test_max_nmse"] - float(np.median(vals))) > 1e-12
                    or abs(c["min_test"] - float(np.min(vals))) > 1e-12
                    or abs(c["max_test"] - float(np.max(vals))) > 1e-12
                    or c["pass_test_001"] != sum(r[f"{tag}_pass_test_001"] == "True" for r in rs)
                    or c["paired_wins_vs_raw"] != sum(float(r[f"{tag}_test_max_nmse"]) < float(r["raw_test_max_nmse"]) for r in rs)):
                bad.append((cfg, tag, "summary"))
    checks.append(("rescue summary medians/passes/wins match runs.csv", not bad))
    # Result-level checks.
    checks.append(("all rescue configs pass 4/4 raw and ema099 (including h12 nonpoly and sin-only)",
                   all(s["summary"][cfg][tag]["pass_test_001"] == 4
                       for cfg in CONFIGS for tag in ("raw", "ema099"))))
    checks.append(("sine-only at later interior time h12 is >10x lower median than h6 at both widths",
                   all(s["summary"][f"sin_h12_w{w}"]["raw"]["median_test_max_nmse"] <
                       0.1 * s["summary"][f"sin_h6_w{w}"]["raw"]["median_test_max_nmse"]
                       for w in (112, 224))))
    checks.append(("12k updates improves sin-only h6 w112 median >2x vs 6k",
                   s["summary"]["sin_h6_12k_w112"]["raw"]["median_test_max_nmse"] <
                   0.5 * s["summary"]["sin_h6_w112"]["raw"]["median_test_max_nmse"]))
    checks.append(("nonpoly h12 passes 4/4 at both widths with median <1e-3 (horizon rescue)",
                   all(s["summary"][f"nonpoly_h12_w{w}"][tag]["pass_test_001"] == 4 and
                       s["summary"][f"nonpoly_h12_w{w}"][tag]["median_test_max_nmse"] < 1e-3
                       for w in (112, 224) for tag in ("raw", "ema099"))))
    checks.append(("sin_last h6 passes 4/4 both widths: max error is output0 abs ~0.006-0.007 while sin at output2 is small",
                   all(s["summary"][f"sin_last_w{w}"]["raw"]["pass_test_001"] == 4 and
                       s["summary"][f"sin_last_w{w}"]["raw"]["median_per_output"][2] < 1e-3 and
                       s["summary"][f"sin_last_w{w}"]["raw"]["median_per_output"][0] > 5e-3
                       for w in (112, 224))))
    checks.append(("ema099 lowers h12 median in all four h12 configs and has >=3/4 paired wins",
                   all(s["summary"][cfg]["ema099"]["median_test_max_nmse"] <
                       s["summary"][cfg]["raw"]["median_test_max_nmse"] and
                       s["summary"][cfg]["ema099"]["paired_wins_vs_raw"] >= 3
                       for cfg in ("sin_h12_w112", "sin_h12_w224",
                                   "nonpoly_h12_w112", "nonpoly_h12_w224"))))
    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    for cfg in CONFIGS:
        st = s["summary"][cfg]
        print(f"{cfg:20s} raw med={st['raw']['median_test_max_nmse']:.5g} pass={st['raw']['pass_test_001']}/4 "
              f"ema med={st['ema099']['median_test_max_nmse']:.5g} pass={st['ema099']['pass_test_001']}/4 "
              f"per={st['raw'].get('median_per_output', st['raw']['median_test_max_nmse'])}")


if __name__ == "__main__":
    main()
