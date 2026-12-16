"""Analysis and frozen gate decisions for the ARC-AOS Phase 2 fusion pilot v1.

Exploration selects among arms using only validation metrics on the fixed
3-seed x 4-family grid.  Confirmation/major evaluate the selected arm on fresh
held-out test splits using the predeclared success thresholds.  Failures are
never dropped or relaxed.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EXP_OUT = ROOT / "experiments" / "phase_02_fusion_v1"
DEFAULT_ARCHIVE = Path.home() / "ARC_Library" / "ARC_AOS_phase2_fusion_v1"
CONFIG_PATH = ROOT / "configs" / "phase2_fusion_v1.json"
VERSION = "phase2_fusion_v1"
FAMILIES = ("polynomial", "nonpolynomial", "recurrent", "mixed")
ARMS = ("NONE", "SHAPE", "CAUSAL", "RESOURCE", "COMBINED")


def finite_vector3(value) -> bool:
    if value is None:
        return False
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return bool(arr.shape == (3,) and np.all(np.isfinite(arr)))


def activation_shape_reduction(record: dict, config: dict) -> float:
    width = int(record.get("width", config["width"]))
    arm = record.get("arm")
    base_shape = width * 8
    if arm == "NONE":
        arm_shape = base_shape
    else:
        arm_shape = int(config["prototype_count"]) * 8
    return 1.0 - arm_shape / base_shape


def base_run_valid(record: dict | None, config: dict) -> bool:
    return bool(record is not None
                and record.get("record_type") == "base"
                and record.get("status") == "ok"
                and int(record.get("updates_completed", -1)) == int(config["base_updates"])
                and int(record.get("updates_cap", -1)) == int(config["base_updates"]))


def fusion_run_success(record: dict | None, config: dict, split: str) -> bool:
    if record is None or record.get("record_type") != "fusion":
        return False
    if (record.get("status") != "ok"
            or int(record.get("updates_completed", -1)) != int(config["fusion_updates"])
            or int(record.get("updates_cap", -1)) != int(config["fusion_updates"])):
        return False
    if split == "validation":
        task = record.get("final_val_nmse")
        ret = record.get("final_val_retention_nmse")
    elif split == "test":
        task = record.get("final_test_nmse")
        ret = record.get("final_test_retention_nmse")
    else:
        raise ValueError(split)
    if not (finite_vector3(task) and finite_vector3(ret)):
        return False
    try:
        reduction = float(activation_shape_reduction(record, config))
    except (TypeError, ValueError, ZeroDivisionError):
        return False
    if not math.isfinite(reduction):
        return False
    task_arr = np.asarray(task, dtype=np.float64)
    ret_arr = np.asarray(ret, dtype=np.float64)
    return bool(np.all(task_arr <= float(config["task_nmse_gate"]))
                and np.all(ret_arr <= float(config["old_retention_nmse_threshold"]))
                and reduction >= float(config["min_activation_resource_reduction"]))


def _worst_metric(records: list[dict], field: str) -> float | None:
    values = []
    for record in records:
        val = record.get(field)
        if finite_vector3(val):
            values.extend(float(v) for v in val)
        else:
            return None
    if not values:
        return None
    return float(max(values))


def arm_summary(base_by_id: dict, fusion_by_id: dict, config: dict,
                stage: str, split: str) -> dict:
    seeds = [int(s) for s in config["model_seeds"][stage]]
    families = list(config["family_list"])
    width = int(config["width"])
    summary = {}
    for arm in config["arms"]:
        runs = []
        base_ok = 0
        base_expected = 0
        validation_successes_by_family = {}
        test_successes_by_family = {}
        missing_runs = []
        base_invalid = []
        for family in families:
            v_count = 0
            t_count = 0
            for seed in seeds:
                base_id = f"base_N{width}_{family}_s{seed}"
                fusion_id = f"fusion_{arm}_N{width}_{family}_s{seed}"
                base_record = base_by_id.get(base_id)
                rec = fusion_by_id.get(fusion_id)
                base_expected += 1
                if base_run_valid(base_record, config):
                    base_ok += 1
                else:
                    base_invalid.append(f"{family}/s{seed}")
                if rec is None:
                    missing_runs.append(f"{family}/s{seed}")
                else:
                    runs.append(rec)
                if base_run_valid(base_record, config) and fusion_run_success(rec, config, "validation"):
                    v_count += 1
                if base_run_valid(base_record, config) and fusion_run_success(rec, config, "test"):
                    t_count += 1
            validation_successes_by_family[family] = v_count
            test_successes_by_family[family] = t_count
        expected_pairs = len(families) * len(seeds)
        all_present = len(runs) == expected_pairs and not missing_runs
        all_base_ok = base_ok == base_expected and not base_invalid
        validation_successes = sum(validation_successes_by_family.values())
        test_successes = sum(test_successes_by_family.values())
        conditions = {
            "all_expected_runs_present": bool(all_present),
            "all_base_runs_ok_and_complete": bool(all_base_ok),
            "all_validation_runs_succeed": bool(validation_successes == expected_pairs),
        }
        summary[arm] = {
            "arm": arm,
            "runs": len(runs),
            "expected_runs": expected_pairs,
            "status_ok": sum(1 for r in runs if r.get("status") == "ok"),
            "base_ok": base_ok,
            "base_expected": base_expected,
            "validation_successes": validation_successes,
            "test_successes": test_successes,
            "validation_successes_by_family": validation_successes_by_family,
            "test_successes_by_family": test_successes_by_family,
            "missing_pairs": missing_runs,
            "base_invalid_pairs": base_invalid,
            "worst_validation_task_nmse": _worst_metric(runs, "final_val_nmse"),
            "worst_validation_retention_nmse": _worst_metric(runs, "final_val_retention_nmse"),
            "worst_test_task_nmse": _worst_metric(runs, "final_test_nmse"),
            "worst_test_retention_nmse": _worst_metric(runs, "final_test_retention_nmse"),
            "eligible_exploration": bool(all(conditions.values())),
            "conditions": conditions,
        }
    return summary


def summarize_base(base_by_id: dict, config: dict) -> dict:
    records = list(base_by_id.values())
    return {
        "total": len(records),
        "status_ok": sum(1 for r in records if r.get("status") == "ok"),
        "complete": sum(1 for r in records if base_run_valid(r, config)),
        "final_val_pass_count": sum(1 for r in records if r.get("final_val_pass")),
        "final_test_pass_count": sum(1 for r in records if r.get("final_test_pass")),
    }


def analyze_explore(base_records: list[dict], fusion_records: list[dict], config: dict) -> dict:
    base_by_id = {r["run_id"]: r for r in base_records}
    fusion_by_id = {r["run_id"]: r for r in fusion_records}
    seeds = [int(s) for s in config["model_seeds"]["explore"]]
    arm_sums = arm_summary(base_by_id, fusion_by_id, config, "explore", "validation")
    candidates = []
    for arm in config["arms"]:
        s = arm_sums[arm]
        candidates.append({
            "arm": arm,
            "eligible": s["eligible_exploration"],
            "conditions": s["conditions"],
            "validation_successes": s["validation_successes"],
            "validation_successes_by_family": s["validation_successes_by_family"],
            "test_successes": s["test_successes"],
            "test_successes_by_family": s["test_successes_by_family"],
            "worst_validation_retention_nmse": s["worst_validation_retention_nmse"],
            "worst_validation_task_nmse": s["worst_validation_task_nmse"],
            "ranking_key": {
                "worst_validation_retention_nmse": s["worst_validation_retention_nmse"],
                "worst_validation_task_nmse": s["worst_validation_task_nmse"],
                "arm_order": ARMS.index(arm),
            },
        })
    eligible = [c for c in candidates if c["eligible"]]
    ranked = sorted(eligible, key=lambda c: (
        c["ranking_key"]["worst_validation_retention_nmse"],
        c["ranking_key"]["worst_validation_task_nmse"],
        c["ranking_key"]["arm_order"],
    ))
    for i, c in enumerate(ranked, 1):
        c["rank"] = i
    selected = ranked[0] if ranked else None
    selected_arm = None if selected is None else selected["arm"]
    return {
        "study": "ARC-AOS", "version": VERSION, "stage": "explore",
        "run_count": len(base_records) + len(fusion_records),
        "base_run_count": len(base_records), "fusion_run_count": len(fusion_records),
        "seeds": seeds, "arms": list(config["arms"]),
        "base_summary": summarize_base(base_by_id, config),
        "arm_summary": arm_sums,
        "candidates": candidates,
        "ranked_eligible": ranked,
        "exploration_selection": selected,
        "selected_arm": selected_arm,
        "exploratory_gate": "PASS" if selected_arm is not None else "FAIL",
        "next_action": ("Run fresh 8-seed phase2_fusion_v1 confirmation on the selected arm."
                        if selected_arm is not None else
                        "Exploration gate FAIL: freeze result; do not enter confirmation "
                        "or major confirmation."),
        "interpretation_note": (
            "Selection uses only exploratory validation quality, old-output retention "
            "and real activation-shape parameter reduction. Held-out test metrics are "
            "reported for context only and are not used to select an arm."),
    }


def analyze_stage(base_records: list[dict], fusion_records: list[dict], config: dict,
                  stage: str, selected_arm: str) -> dict:
    base_by_id = {r["run_id"]: r for r in base_records}
    fusion_by_id = {r["run_id"]: r for r in fusion_records}
    summaries = arm_summary(base_by_id, fusion_by_id, config, stage, "test")
    seeds = [int(s) for s in config["model_seeds"][stage]]
    families = list(config["family_list"])
    width = int(config["width"])
    config_prefix = "confirmation" if stage == "confirm" else "major"
    min_per = int(config[f"{config_prefix}_min_successes_per_family"])
    min_total = int(config[f"{config_prefix}_min_total_successes"])
    if selected_arm not in summaries:
        raise ValueError("selected_arm not in configured arms")
    selected = summaries[selected_arm]
    success_by_family = selected["test_successes_by_family"]
    total = selected["test_successes"]
    expected_base = len(families) * len(seeds)
    expected_fusion = expected_base * len(config["arms"])
    expected_fusion_ids = {
        f"fusion_{arm}_N{width}_{family}_s{seed}"
        for arm in config["arms"] for family in families for seed in seeds
    }
    expected_base_ids = {
        f"base_N{width}_{family}_s{seed}"
        for family in families for seed in seeds
    }
    grid_complete = bool(
        len(base_records) == expected_base and len(fusion_records) == expected_fusion
        and set(base_by_id) == expected_base_ids
        and set(fusion_by_id) == expected_fusion_ids
    )
    conditions = {}
    for family in families:
        conditions[f"{family}_test_successes_ge_{min_per}"] = bool(
            success_by_family[family] >= min_per)
    conditions[f"total_test_successes_ge_{min_total}"] = bool(total >= min_total)
    conditions["complete_expected_grid"] = grid_complete
    passed = bool(all(conditions.values()))
    return {
        "study": "ARC-AOS", "version": VERSION, "stage": stage,
        "run_count": len(base_records) + len(fusion_records),
        "base_run_count": len(base_records), "fusion_run_count": len(fusion_records),
        "seeds": seeds, "selected_arm": selected_arm,
        "required_per_family": min_per, "required_total": min_total,
        "selected_arm_test_successes_total": total,
        "selected_arm_test_successes_by_family": success_by_family,
        "grid_complete": grid_complete,
        "arm_summary": summaries,
        "base_summary": summarize_base(base_by_id, config),
        "conditions": conditions,
        "decision": "PASS" if passed else "FAIL",
        "next_action": (
            "Run fresh 20-seed phase2_fusion_v1 major confirmation unchanged."
            if passed and stage == "confirm" else
            "Write implementation-specific phase2_fusion_v1 result report; no "
            "circuit-sharing claim and no automatic Phase 3 authorization."
            if passed and stage == "major" else
            "Freeze failed stage; do not advance; preserve records and report honestly."),
    }


def sanitize(obj):
    if isinstance(obj, float) and (math.isinf(obj) or math.isnan(obj)):
        return "inf" if obj > 0 else ("-inf" if obj < 0 else "nan")
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    return obj


def load_records(directory: Path) -> list[dict]:
    records = []
    if not directory.exists():
        return records
    for path in sorted(directory.glob("*.json")):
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
    archive = args.archive.resolve()
    base_records = load_records(archive / args.stage / "base" / "records")
    fusion_records = load_records(archive / args.stage / "fusion" / "records")
    if args.stage == "explore":
        result = analyze_explore(base_records, fusion_records, config)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "explore_analysis.json").write_text(
            json.dumps(sanitize(result), indent=2, allow_nan=False) + "\n")
        selection = {
            "version": VERSION,
            "exploratory_gate": result["exploratory_gate"],
            "selected_arm": result["selected_arm"],
            "next_action": result["next_action"],
            "candidates": [
                {k: c[k] for k in ("arm", "eligible", "conditions",
                                   "validation_successes",
                                   "validation_successes_by_family",
                                   "worst_validation_retention_nmse",
                                   "worst_validation_task_nmse",
                                   "ranking_key")}
                | {"rank": c.get("rank")}
                for c in result["candidates"]
            ],
        }
        (args.out / "explore_selection.json").write_text(
            json.dumps(sanitize(selection), indent=2, allow_nan=False) + "\n")
        print(json.dumps({"stage": "explore",
                          "exploratory_gate": result["exploratory_gate"],
                          "selected_arm": result["selected_arm"],
                          "eligible_arms": sum(1 for c in result["candidates"] if c["eligible"]),
                          "validation_successes": {a: result["arm_summary"][a]["validation_successes"]
                                                   for a in config["arms"]}}), flush=True)
        return 0
    if args.stage == "confirm":
        selection_path = args.out / "explore_selection.json"
        if not selection_path.exists():
            raise SystemExit("explore_selection.json missing")
        selection = json.loads(selection_path.read_text())
        if selection.get("exploratory_gate") != "PASS" or not selection.get("selected_arm"):
            raise SystemExit("exploration did not PASS; confirmation analysis not authorized")
        selected_arm = selection["selected_arm"]
    else:
        confirm_path = args.out / "confirm_analysis.json"
        if not confirm_path.exists():
            raise SystemExit("confirm_analysis.json missing")
        confirm = json.loads(confirm_path.read_text())
        if confirm.get("decision") != "PASS" or not confirm.get("selected_arm"):
            raise SystemExit("confirmation did not PASS; major analysis not authorized")
        selected_arm = confirm["selected_arm"]
    result = analyze_stage(base_records, fusion_records, config, args.stage, selected_arm)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.stage}_analysis.json").write_text(
        json.dumps(sanitize(result), indent=2, allow_nan=False) + "\n")
    print(json.dumps({"stage": args.stage, "decision": result["decision"],
                      "selected_arm": result["selected_arm"],
                      "conditions": result["conditions"],
                      "selected_arm_test_successes_by_family":
                          result["selected_arm_test_successes_by_family"],
                      "selected_arm_test_successes_total":
                          result["selected_arm_test_successes_total"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
