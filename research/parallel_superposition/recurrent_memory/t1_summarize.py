"""Summarize T1 exploration (80 runs) and the joint update-curve cause analysis."""
from __future__ import annotations
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def summarize_rows(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    out = defaultdict(list)
    for r in rows:
        out[f"{r['variant']}|w{r['width']}|{r['group']}"].append(r)
    res = {}
    for k, items in sorted(out.items()):
        res[k] = {
            "n": len(items),
            "pass_group": sum(r["pass_group"] == "True" for r in items),
            "pass_main_task": sum(r["pass_main_task"] == "True" for r in items),
            "seeds_pass_group": [int(r["seed"]) for r in items if r["pass_group"] == "True"],
            "median_max_req_nmse": float(np.median([float(r["max_req_nmse"]) for r in items])),
            "median_main_max_nmse": float(np.median([float(r["main_task_max_nmse"]) for r in items])),
            "median_unrewarded_mse": float(np.median([float(r["unrewarded_mse"]) for r in items])),
        }
    return res


def main():
    sq = summarize_rows(HERE / "t1_explore_square_runs.csv")
    fo = summarize_rows(HERE / "t1_explore_fourth_runs.csv")
    joint_sq = {w: sq[f"square|w{w}|joint"]["pass_group"] for w in (14, 28)}
    gate = {f"square_w{w}_joint_ge4of5": bool(joint_sq[w] >= 4) for w in (14, 28)}
    # update curve cause analysis
    rows = list(csv.DictReader(open(HERE / "t1_diagnose_joint_update_curve.csv", encoding="utf-8")))
    curve = defaultdict(dict)
    for r in rows:
        curve[int(r["width"])].setdefault(int(r["updates"]), []).append(r)
    curve_summary = {}
    for w, by_u in curve.items():
        curve_summary[str(w)] = {}
        for u, items in sorted(by_u.items()):
            passes = [int(x["seed"]) for x in items if float(x["test_max"]) <= 0.01]
            curve_summary[str(w)][str(u)] = {
                "n": len(items), "pass": len(passes), "pass_seeds": passes,
                "median_test_max": float(np.median([float(x["test_max"]) for x in items])),
                "median_train_max": float(np.median([float(x["train_max"]) for x in items])),
                "median_abs_train_minus_test": float(np.median([abs(float(x["train_max"]) - float(x["test_max"])) for x in items])),
            }
    out = {
        "explore_runs": len(list(csv.DictReader(open(HERE / "t1_explore_square_runs.csv")))) + len(list(csv.DictReader(open(HERE / "t1_explore_fourth_runs.csv")))),
        "explore_square": sq,
        "explore_fourth": fo,
        "exploration_gate_square_joint_ge4of5": gate,
        "exploration_gate_pass": bool(any(gate.values())),
        "confirmation_executed": False,
        "cause_analysis_update_curve": curve_summary,
    }
    (HERE / "t1_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
