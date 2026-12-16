"""Analysis and frozen gate decisions for the Phase 1 kernel v1 study.

Thresholds, paired-ratio definitions, censoring rules, ranking and
confirmation/major criteria are identical to Phase 1 v1; only the version,
config, seeds and record locations differ.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP_OUT = ROOT / "experiments" / "phase_01_kernel_v1"
DEFAULT_ARCHIVE = Path.home() / "ARC_Library" / "ARC_AOS_phase1_kernel_v1"
CONFIG_PATH = ROOT / "configs" / "phase1_kernel_v1.json"
VERSION = "phase1_kernel_v1"
FAMILIES = ("polynomial", "nonpolynomial", "recurrent", "mixed")
FAMILY_ORDER = {name: i for i, name in enumerate(FAMILIES)}
METHODS = ("A0", "A1", "A2", "A3", "A4")


def median(values):
    vals = sorted(float(v) for v in values)
    n = len(vals)
    if n == 0:
        raise ValueError("empty median")
    if n % 2:
        return vals[n // 2]
    return 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def run_is_valid(run: dict) -> bool:
    return run["status"] == "ok" and run["updates_completed"] == run["updates_cap"]


def a2_eligible_record(run: dict) -> bool:
    return (run_is_valid(run) and run["first_hit_update"] is not None
            and bool(run["final_val_pass"]))


def paired_decision(a2: dict, base: dict, cap: int, require_test: bool = False) -> dict:
    """Conservative paired CPU-ratio upper bound and certification flag."""
    if require_test:
        a2_ok = (run_is_valid(a2) and a2["first_hit_update"] is not None
                 and bool(a2["final_test_pass"]))
    else:
        a2_ok = a2_eligible_record(a2)
    if not a2_ok:
        return {"upper_bound": math.inf, "certified_cheaper": False,
                "kind": "uncertifiable_a2", "raw_ratio": None}
    a_hit = float(a2["first_hit_cpu"])
    if base["status"] != "ok" and base["first_hit_update"] is None:
        return {"upper_bound": math.inf, "certified_cheaper": False,
                "kind": "baseline_failure_before_gate", "raw_ratio": None}
    if not run_is_valid(base):
        return {"upper_bound": math.inf, "certified_cheaper": False,
                "kind": "baseline_incomplete", "raw_ratio": None}
    if base["first_hit_update"] is not None:
        b_hit = float(base["first_hit_cpu"])
        if not (b_hit > 0 and math.isfinite(b_hit)):
            return {"upper_bound": math.inf, "certified_cheaper": False,
                    "kind": "invalid_baseline_timing", "raw_ratio": None}
        ratio = a_hit / b_hit
        return {"upper_bound": ratio, "certified_cheaper": bool(ratio < 1.0),
                "kind": "observed", "raw_ratio": ratio}
    d_b = float(base["final_cpu"])
    if not (d_b > 0 and math.isfinite(d_b)):
        return {"upper_bound": math.inf, "certified_cheaper": False,
                "kind": "invalid_censor_endpoint", "raw_ratio": None}
    upper = a_hit / d_b
    return {"upper_bound": upper, "certified_cheaper": bool(upper <= 1.0),
            "kind": "baseline_administratively_censored", "raw_ratio": None}


def lower_update_endpoint(run: dict, cap: int) -> float:
    if run["status"] == "ok" and run["first_hit_update"] is not None:
        return float(run["first_hit_update"])
    if run["status"] == "ok" and run["first_hit_update"] is None:
        return float(cap)
    return 0.0


def method_summary(records: list[dict]) -> dict:
    summary = {}
    for m in METHODS:
        runs = [r for r in records if r["method"] == m]
        summary[m] = {
            "runs": len(runs), "status_ok": sum(1 for r in runs if r["status"] == "ok"),
            "first_hit_count": sum(1 for r in runs if r["first_hit_update"] is not None),
            "final_val_pass_count": sum(1 for r in runs if r["final_val_pass"]),
            "final_test_pass_count": sum(1 for r in runs if r["final_test_pass"]),
            "admin_censored_count": sum(
                1 for r in runs if r["status"] == "ok" and r["first_hit_update"] is None),
        }
    return summary


def analyze_explore(records: list[dict], config: dict) -> dict:
    cap = int(config["updates"])
    by_id = {(r["method"], int(r["cell_width"]), r["family"], int(r["seed"])): r
             for r in records}
    seeds = [int(s) for s in config["model_seeds"]["explore"]]
    candidates = []
    for cell_width in [int(w) for w in config["widths"]]:
        for family in config["families"]:
            cell_runs = {
                m: [by_id[(m, cell_width, family, s)] for s in seeds
                    if (m, cell_width, family, s) in by_id]
                for m in METHODS
            }
            a2 = cell_runs["A2"]
            a2_all = len(a2) == len(seeds) and all(a2_eligible_record(r) for r in a2)
            med_lower = {}
            censor_counts = {}
            for b in ("A0", "A4"):
                runs = cell_runs[b]
                med_lower[b] = median([lower_update_endpoint(r, cap) for r in runs]) if runs else 0.0
                censor_counts[b] = sum(
                    1 for r in runs if r["status"] == "ok" and r["first_hit_update"] is None)
            paired = {}
            conditions = {"a2_all_seeds_hit_and_final_val_pass": bool(a2_all),
                          "A0_median_update_lower_bound_ge_2000": bool(med_lower["A0"] >= 2000.0),
                          "A4_median_update_lower_bound_ge_2000": bool(med_lower["A4"] >= 2000.0)}
            for b in ("A0", "A4"):
                pre = []
                for s in seeds:
                    a = by_id.get(("A2", cell_width, family, s))
                    base = by_id.get((b, cell_width, family, s))
                    if a is None or base is None:
                        pre.append({"seed": s, "upper_bound": math.inf,
                                    "certified_cheaper": False, "kind": "missing_run",
                                    "raw_ratio": None})
                    else:
                        item = paired_decision(a, base, cap)
                        item["seed"] = s
                        pre.append(item)
                med_bound = median([p["upper_bound"] for p in pre]) if pre else math.inf
                wins = sum(1 for p in pre if p["certified_cheaper"])
                paired[b] = {"pairs": pre, "median_upper_bound": med_bound,
                             "certified_cheaper_pairs": wins}
                conditions[f"{b}_certified_cheaper_ge_2_of_3"] = bool(wins >= 2)
                conditions[f"{b}_median_upper_bound_le_0.70"] = bool(med_bound <= 0.70)
            eligible = bool(all(conditions.values()))
            worst_median = max(paired["A0"]["median_upper_bound"],
                               paired["A4"]["median_upper_bound"])
            candidate = {
                "cell_width": cell_width, "family": family, "eligible": eligible,
                "conditions": conditions,
                "a2_final_val_pass_count": sum(1 for r in a2 if r["final_val_pass"]),
                "a2_first_hit_count": sum(1 for r in a2 if r["first_hit_update"] is not None),
                "baseline_median_update_lower_bound": med_lower,
                "baseline_admin_censor_counts": censor_counts,
                "paired": paired,
                "worst_median_ratio_upper_bound": worst_median,
                "ranking_key": {
                    "neg_min_censor_count": -min(censor_counts["A0"], censor_counts["A4"]),
                    "neg_sum_censor_count": -(censor_counts["A0"] + censor_counts["A4"]),
                    "neg_min_median_update_lower_bound": -min(med_lower["A0"], med_lower["A4"]),
                    "worst_median_ratio_upper_bound": worst_median,
                    "width": cell_width,
                    "family_order": FAMILY_ORDER[family],
                },
            }
            candidates.append(candidate)
    eligible_rows = [c for c in candidates if c["eligible"]]
    def sort_key(c):
        k = c["ranking_key"]
        return (k["neg_min_censor_count"], k["neg_sum_censor_count"],
                k["neg_min_median_update_lower_bound"],
                k["worst_median_ratio_upper_bound"], k["width"], k["family_order"])
    ranked = sorted(eligible_rows, key=sort_key)
    for i, c in enumerate(ranked, 1):
        c["rank"] = i
    selected = ranked[0] if ranked else None
    return {
        "study": "ARC-AOS", "version": VERSION, "stage": "explore",
        "run_count": len(records), "seeds": seeds,
        "method_summary": method_summary(records),
        "candidates": candidates,
        "ranked_eligible": ranked,
        "exploration_selection": selected,
        "exploratory_gate": "PASS" if selected is not None else "FAIL",
        "selected_cell": None if selected is None else {
            "cell_width": selected["cell_width"], "family": selected["family"]},
        "next_action": ("Run fresh 8-seed kernel-v1 confirmation on the selected cell."
                        if selected is not None else
                        "Exploration gate FAIL: freeze result; do not enter confirmation or "
                        "major confirmation; no rescue of Phase 1 v1."),
        "interpretation_note": (
            "Selection uses only exploratory validation, timing and status records. "
            "First-hit CPU measures validation-threshold acquisition; final test is a "
            "final-checkpoint safeguard and cannot validate the earlier checkpoint."),
    }


def analyze_stage(records: list[dict], config: dict, stage: str, selected: dict) -> dict:
    seeds = [int(s) for s in config["model_seeds"][stage]]
    cap = int(config["updates"])
    by_id = {(r["method"], int(r["seed"])): r for r in records}
    a2_runs = [by_id[("A2", s)] for s in seeds if ("A2", s) in by_id]
    a2_success = sum(1 for r in a2_runs if r["final_test_pass"])
    summary = method_summary(records)
    if stage == "confirm":
        min_success = int(config["confirmation_min_final_quality_successes"])
        min_wins = int(config["confirmation_min_paired_wins"])
    else:
        min_success = int(config["major_min_final_quality_successes"])
        min_wins = int(config["major_min_paired_wins"])
    threshold = float(config["relative_cost_threshold"])
    conditions = {
        f"a2_final_test_successes_ge_{min_success}": bool(a2_success >= min_success),
        "a2_success_not_below_A0": bool(a2_success >= summary["A0"]["final_test_pass_count"]),
        "a2_success_not_below_A4": bool(a2_success >= summary["A4"]["final_test_pass_count"]),
    }
    paired_summary = {}
    for b in ("A0", "A4"):
        pairs = []
        for s in seeds:
            a, base = by_id.get(("A2", s)), by_id.get((b, s))
            if a is None or base is None:
                pairs.append({"seed": s, "upper_bound": math.inf,
                              "certified_cheaper": False, "kind": "missing"})
            else:
                item = paired_decision(a, base, cap, require_test=True)
                item["seed"] = s
                pairs.append(item)
        med = median([p["upper_bound"] for p in pairs]) if pairs else math.inf
        wins = sum(1 for p in pairs if p["certified_cheaper"])
        paired_summary[b] = {"pairs": pairs, "median_upper_bound": med,
                             "certified_cheaper_pairs": wins}
        conditions[f"{b}_median_upper_bound_le_{threshold}"] = bool(med <= threshold)
        conditions[f"{b}_certified_cheaper_pairs_ge_{min_wins}"] = bool(wins >= min_wins)
    passed = bool(all(conditions.values()) and len(records) == len(seeds) * len(METHODS)
                  and all(r["status"] == "ok" for r in records))
    return {
        "study": "ARC-AOS", "version": VERSION, "stage": stage,
        "run_count": len(records), "seeds": seeds,
        "selected_cell": selected,
        "method_summary": summary,
        "a2_final_test_successes": a2_success,
        "required_successes": min_success, "required_wins": min_wins,
        "relative_cost_threshold": threshold,
        "paired": paired_summary, "conditions": conditions,
        "decision": "PASS" if passed else "FAIL",
        "next_action": (
            "Run fresh 20-seed kernel-v1 major confirmation unchanged."
            if passed and stage == "confirm" else
            "Write implementation-specific kernel-v1 result report; no automatic Phase 2 "
            "authorization and no circuit-sharing claim." if passed and stage == "major" else
            "Freeze failed stage; do not advance; preserve records and report honestly."),
    }


def sanitize(obj):
    if isinstance(obj, float) and (math.isinf(obj) or math.isnan(obj)):
        return "inf" if obj > 0 else ("-inf" if obj < 0 else "nan")
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    return obj


def load_records(archive: Path) -> list[dict]:
    records = []
    for path in sorted((archive / "records").glob("*.json")):
        records.append(json.loads(path.read_text()))
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("explore", "confirm", "major"), default="explore")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--out", type=Path, default=EXP_OUT)
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    if config.get("version") != VERSION:
        raise SystemExit("unexpected config version")
    records = load_records(args.archive.resolve() / args.stage)
    if args.stage == "explore":
        result = analyze_explore(records, config)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "explore_analysis.json").write_text(
            json.dumps(sanitize(result), indent=2, allow_nan=False) + "\n")
        selection_view = {
            "version": VERSION,
            "exploratory_gate": result["exploratory_gate"],
            "selected_cell": result["selected_cell"],
            "next_action": result["next_action"],
            "candidates": [
                {
                    "cell_width": c["cell_width"], "family": c["family"],
                    "eligible": c["eligible"], "conditions": c["conditions"],
                    "a2_first_hit_count": c["a2_first_hit_count"],
                    "a2_final_val_pass_count": c["a2_final_val_pass_count"],
                    "baseline_median_update_lower_bound": c["baseline_median_update_lower_bound"],
                    "baseline_admin_censor_counts": c["baseline_admin_censor_counts"],
                    "median_ratio_upper_bound": {
                        b: c["paired"][b]["median_upper_bound"] for b in ("A0", "A4")},
                    "certified_cheaper_pairs": {
                        b: c["paired"][b]["certified_cheaper_pairs"] for b in ("A0", "A4")},
                    "worst_median_ratio_upper_bound": c["worst_median_ratio_upper_bound"],
                    "ranking_key": c["ranking_key"],
                    "rank": c.get("rank"),
                } for c in result["candidates"]
            ],
        }
        (args.out / "explore_selection.json").write_text(
            json.dumps(sanitize(selection_view), indent=2, allow_nan=False) + "\n")
        print(json.dumps({"stage": "explore",
                          "exploratory_gate": result["exploratory_gate"],
                          "selected_cell": result["selected_cell"],
                          "eligible_cells": sum(1 for c in result["candidates"] if c["eligible"]),
                          "method_summary": result["method_summary"]}), flush=True)
        return 0
    if args.stage == "confirm":
        selection_path = args.out / "explore_selection.json"
        if not selection_path.exists():
            raise SystemExit("explore_selection.json missing")
        selection = json.loads(selection_path.read_text())
        if selection.get("exploratory_gate") != "PASS" or not selection.get("selected_cell"):
            raise SystemExit("exploration did not PASS; confirmation analysis not authorized")
        selected = selection["selected_cell"]
    else:
        confirm_path = args.out / "confirm_analysis.json"
        if not confirm_path.exists():
            raise SystemExit("confirm_analysis.json missing")
        confirm = json.loads(confirm_path.read_text())
        if confirm.get("decision") != "PASS":
            raise SystemExit("confirmation did not PASS; major analysis not authorized")
        selected = confirm["selected_cell"]
    result = analyze_stage(records, config, args.stage, selected)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.stage}_analysis.json").write_text(
        json.dumps(sanitize(result), indent=2, allow_nan=False) + "\n")
    print(json.dumps({"stage": args.stage, "decision": result["decision"],
                      "selected_cell": result["selected_cell"],
                      "conditions": result["conditions"],
                      "a2_final_test_successes": result["a2_final_test_successes"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
