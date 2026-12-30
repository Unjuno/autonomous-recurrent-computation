"""Consistency checks for pilot_v3 (width/recipe scaling) and phase_comm clamp."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def check_summary(rows, summary, key_fields):
    bad = []
    for rkey, groups in summary.items():
        for g, ws in groups.items():
            for w, arms in ws.items():
                for arm, st in arms.items():
                    rs = [r for r in rows
                          if r["recipe"] == rkey and r["group"] == g
                          and str(r["width"]) == w and f"D{r['clamp_steps']}" == arm]
                    if len(rs) != st["n"]:
                        bad.append((rkey, g, w, arm, "n"))
                        continue
                    mv = float(np.median([float(r["val_max_nmse_final"]) for r in rs]))
                    mt = float(np.median([float(r["test_max_nmse"]) for r in rs]))
                    pv = sum(r["pass_val_001"] == "True" for r in rs)
                    pt = sum(r["pass_test_001"] == "True" for r in rs)
                    if abs(mv - st["median_val_max_nmse"]) > 1e-12 or \
                       abs(mt - st["median_test_max_nmse"]) > 1e-12 or \
                       pv != st["pass_val_001"] or pt != st["pass_test_001"]:
                        bad.append((rkey, g, w, arm))
    return bad


def main():
    checks = []
    for tag, nruns, ncurve, width_set, recipes in (
            ("v3_widths", 64, 64, {"14", "56"}, {"adam_const"}),
            ("v3_adamwcos", 32, 32, {"28"}, {"adamw_cosine"})):
        rows = list(csv.DictReader(open(HERE / f"io_time_{tag}_runs.csv", encoding="utf-8")))
        s = json.load(open(HERE / f"io_time_{tag}_summary.json", encoding="utf-8"))
        curves = json.load(open(HERE / f"io_time_{tag}_curves.json", encoding="utf-8"))
        checks.append((f"{tag} rows {nruns}", len(rows) == nruns))
        checks.append((f"{tag} recipes/groups/widths/clamps/seeds complete",
                       {r["recipe"] for r in rows} == recipes and
                       {r["group"] for r in rows} == {"common", "heterogeneous"} and
                       {str(r["width"]) for r in rows} == width_set and
                       {int(r["clamp_steps"]) for r in rows} == {0, 2} and
                       {int(r["seed"]) for r in rows} == set(range(9801, 9809))))
        bad = check_summary(rows, s["summary"], None)
        checks.append((f"{tag} summary matches runs", not bad))
        checks.append((f"{tag} curves {ncurve} x25 finite",
                       len(curves) == ncurve and all(len(c["curve"]) == 25 and
                                                     all(np.isfinite(v[1]) for v in c["curve"])
                                                     for c in curves)))

    s_w = json.load(open(HERE / "io_time_v3_widths_summary.json", encoding="utf-8"))["summary"]["adam_const"]
    # Width reproduction is mixed: common N56 D2 worse, hetero N14 D2 worse, hetero N56 modest mixed
    checks.append(("v3 common N56 D2 median worse than D0",
                   s_w["common"]["56"]["D2"]["median_test_max_nmse"] >
                   s_w["common"]["56"]["D0"]["median_test_max_nmse"]))
    checks.append(("v3 hetero N14 D2 pass worse than D0",
                   s_w["heterogeneous"]["14"]["D2"]["pass_test_001"] <
                   s_w["heterogeneous"]["14"]["D0"]["pass_test_001"]))
    checks.append(("v3 hetero N56 D2 pass improves 5->6 and median slightly lower",
                   s_w["heterogeneous"]["56"]["D0"]["pass_test_001"] == 5 and
                   s_w["heterogeneous"]["56"]["D2"]["pass_test_001"] == 6 and
                   s_w["heterogeneous"]["56"]["D2"]["median_test_max_nmse"] <
                   s_w["heterogeneous"]["56"]["D0"]["median_test_max_nmse"]))
    s_c = json.load(open(HERE / "io_time_v3_adamwcos_summary.json", encoding="utf-8"))["summary"]["adamw_cosine"]
    checks.append(("v3 AdamW-cosine common D2 neutral (worse median, wins 2/8)",
                   s_c["common"]["28"]["D2"]["median_test_max_nmse"] >
                   s_c["common"]["28"]["D0"]["median_test_max_nmse"] and
                   s_c["common"]["28"]["D2"]["paired_wins_vs_D0"] == 2))
    checks.append(("v3 AdamW-cosine hetero D2 modest gain (wins 5/8, lower median, pass 8/8 both)",
                   s_c["heterogeneous"]["28"]["D0"]["pass_test_001"] == 8 and
                   s_c["heterogeneous"]["28"]["D2"]["pass_test_001"] == 8 and
                   s_c["heterogeneous"]["28"]["D2"]["paired_wins_vs_D0"] == 5 and
                   s_c["heterogeneous"]["28"]["D2"]["median_test_max_nmse"] <
                   s_c["heterogeneous"]["28"]["D0"]["median_test_max_nmse"]))

    # phase-comm clamp pilot
    prows = list(csv.DictReader(open(HERE / "io_time_phase_comm_clamp_v1_runs.csv", encoding="utf-8")))
    psum = json.load(open(HERE / "io_time_phase_comm_clamp_v1_summary.json", encoding="utf-8"))
    checks.append(("phase_comm rows 2 clamps x4 seeds", len(prows) == 8))
    checks.append(("phase_comm D0 gradient check exact 0",
                   [r for r in prows if r["clamp_steps"] == "0" and r["seed"] == "7001"][0]["grad_check_D0_max_diff"] == "0.0"))
    checks.append(("phase_comm both arms 4/4 pass",
                   psum["summary"]["D0"]["pass_test_both_001"] == 4 and
                   psum["summary"]["D2"]["pass_test_both_001"] == 4))
    checks.append(("phase_comm D2 slightly worse than D0 median product/recall",
                   psum["summary"]["D2"]["median_test_max_product_nmse"] >
                   psum["summary"]["D0"]["median_test_max_product_nmse"] and
                   psum["summary"]["D2"]["median_test_max_recall_nmse"] >
                   psum["summary"]["D0"]["median_test_max_recall_nmse"]))
    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    print("phase_comm med prod D0/D2:", round(psum["summary"]["D0"]["median_test_max_product_nmse"], 6),
          round(psum["summary"]["D2"]["median_test_max_product_nmse"], 6))
    print("v3 adamw hetero med D0/D2:",
          round(s_c["heterogeneous"]["28"]["D0"]["median_test_max_nmse"], 6),
          round(s_c["heterogeneous"]["28"]["D2"]["median_test_max_nmse"], 6))


if __name__ == "__main__":
    main()
