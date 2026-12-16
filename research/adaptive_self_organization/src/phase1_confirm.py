"""ARC-AOS Phase 1 fresh-seed confirmation (8 seeds) and major confirmation (20).

Uses the selected width/family frozen from exploration without modification.
Data and model seeds are fresh per stage.  The per-run engine, protocol and
timing are identical to the frozen exploration runner (imported read-only).
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import concurrent.futures
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.phase1_runner import (  # noqa: E402
    CONFIG_PATH, FAMILIES, METHODS, family_targets, run_one,
    sha256_file, write_public_tables,
)

EXP_OUT = ROOT / "experiments" / "phase_01_exploration"
STAGES = {
    "confirm": {"dataseed_key": "confirm", "seed_key": "confirm", "label": "phase_01_confirm"},
    "major": {"dataseed_key": "major", "seed_key": "major", "label": "phase_01_major"},
}


def text_hash(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    import hashlib
    return hashlib.sha256(raw).hexdigest()


def stage_dirs(stage: str, archive_arg: Path | None):
    meta = STAGES[stage]
    archive = archive_arg or (Path.home() / "ARC_Library" / f"ARC_AOS_{meta['label']}_v1")
    return archive.resolve(), (ROOT / "experiments" / meta["label"]).resolve()


def prepare_data(config: dict, stage: str, archive: Path) -> Path:
    seed = int(config["data_seeds"][STAGES[stage]["dataseed_key"]])
    path = archive / "data" / f"{stage}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    raw = rng.uniform(-1.0, 1.0, (4608, 2))
    payload = {
        "raw_train": raw[:2048], "raw_validation": raw[2048:2560],
        "raw_test": raw[2560:], "seed": np.array(seed, dtype=np.int64),
    }
    for family in FAMILIES:
        for split, raw_split in (("train", raw[:2048]),
                                 ("validation", raw[2048:2560]),
                                 ("test", raw[2560:])):
            payload[f"{family}_{split}"] = family_targets(raw_split, family)
    np.savez_compressed(path, **payload)
    return path


def load_selected_cell() -> dict:
    selection_path = EXP_OUT / "selection.json"
    if not selection_path.exists():
        raise SystemExit("exploration selection.json missing; cannot enter confirmation")
    selection = json.loads(selection_path.read_text())
    if selection.get("exploratory_gate") != "PASS" or not selection.get("selected_cell"):
        raise SystemExit("exploration gate did not PASS; confirmation is not authorized")
    return selection["selected_cell"]


def build_tasks(config: dict, stage: str, selected: dict, archive: Path, data_path: Path) -> list[dict]:
    meta = STAGES[stage]
    seeds = [int(s) for s in config["model_seeds"][meta["seed_key"]]]
    cell_width = int(selected["cell_width"])
    family = selected["family"]
    matched = int(config["matched_widths"][str(cell_width)])
    tasks = []
    for method in config["methods"]:
        width = matched if method == "A4" else cell_width
        for seed in seeds:
            tasks.append({
                "config": config, "method": method, "cell_width": cell_width,
                "width": width, "family": family, "seed": seed,
                "archive": str(archive), "data_path": str(data_path),
                "run_id": f"{method}_N{cell_width}_{family}_s{seed}",
            })
    tasks.sort(key=lambda t: (-t["width"], t["method"], t["seed"]))
    return tasks


def freeze_stage(config: dict, stage: str, selected: dict, archive: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    data_path = archive / "data" / f"{stage}.npz"
    files = [
        ROOT / "configs" / "phase1_v1.json",
        ROOT / "preregistration" / "PHASE1_V1.md",
        ROOT / "src" / "model.py",
        ROOT / "src" / "phase1_runner.py",
        ROOT / "src" / "phase1_confirm.py",
        REPO / "arc" / "core.py",
    ]
    freeze = {
        "study": "ARC-AOS", "version": f"phase1_{stage}_v1",
        "stage": stage, "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selected_cell": selected,
        "exploration_selection_sha256": text_hash(EXP_OUT / "selection.json"),
        "exploration_verification_sha256": text_hash(EXP_OUT / "verification.json"),
        "model_seeds": [int(s) for s in config["model_seeds"][STAGES[stage]["seed_key"]]],
        "data_seed": int(config["data_seeds"][STAGES[stage]["dataseed_key"]]),
        "workers": 1, "updates": int(config["updates"]),
        "text_files": {str(p.relative_to(REPO)).replace("\\", "/"): text_hash(p) for p in files},
        "dataset_sha256_raw": sha256_file(data_path),
    }
    (out / "freeze.json").write_text(json.dumps(freeze, indent=2) + "\n")
    return freeze


def analyze_stage(records: list[dict], config: dict, stage: str) -> dict:
    from src.phase1_analyze import median
    seeds = [int(s) for s in config["model_seeds"][STAGES[stage]["seed_key"]]]
    cap = int(config["updates"])
    by_id = {(r["method"], int(r["seed"])): r for r in records}

    def a2_ok(r):
        return (r["status"] == "ok" and r["first_hit_update"] is not None
                and bool(r["final_test_pass"]))

    def paired(a2, base):
        if not a2_ok(a2):
            return {"upper_bound": math.inf, "certified_cheaper": False, "kind": "uncertifiable_a2"}
        c_a = float(a2["first_hit_cpu"])
        if base["status"] != "ok" and base["first_hit_update"] is None:
            return {"upper_bound": math.inf, "certified_cheaper": False, "kind": "baseline_failure_before_gate"}
        if not (base["status"] == "ok" and base["updates_completed"] == cap):
            return {"upper_bound": math.inf, "certified_cheaper": False, "kind": "baseline_incomplete"}
        if base["first_hit_update"] is not None:
            c_b = float(base["first_hit_cpu"])
            ratio = c_a / c_b if c_b > 0 and math.isfinite(c_b) else math.inf
            return {"upper_bound": ratio, "certified_cheaper": bool(ratio < 1.0), "kind": "observed"}
        d_b = float(base["final_cpu"])
        upper = c_a / d_b if d_b > 0 and math.isfinite(d_b) else math.inf
        return {"upper_bound": upper, "certified_cheaper": bool(upper <= 1.0), "kind": "baseline_censored"}

    method_summary = {}
    for m in METHODS:
        runs = [by_id[(m, s)] for s in seeds if (m, s) in by_id]
        method_summary[m] = {
            "runs": len(runs), "status_ok": sum(1 for r in runs if r["status"] == "ok"),
            "first_hit_count": sum(1 for r in runs if r["first_hit_update"] is not None),
            "final_val_pass_count": sum(1 for r in runs if r["final_val_pass"]),
            "final_test_pass_count": sum(1 for r in runs if r["final_test_pass"]),
            "admin_censored_count": sum(1 for r in runs if r["status"] == "ok" and r["first_hit_update"] is None),
        }
    a2_runs = [by_id[("A2", s)] for s in seeds if ("A2", s) in by_id]
    a2_success = sum(1 for r in a2_runs if r["final_test_pass"])
    if stage == "confirm":
        min_success, min_wins = int(config["confirmation_min_final_quality_successes"]), int(config["confirmation_min_paired_wins"])
    else:
        min_success, min_wins = int(config["major_min_final_quality_successes"]), int(config["major_min_paired_wins"])
    threshold = float(config["relative_cost_threshold"])
    conditions = {
        f"a2_final_test_successes_ge_{min_success}": bool(a2_success >= min_success),
        "a2_success_not_below_A0": bool(a2_success >= method_summary["A0"]["final_test_pass_count"]),
        "a2_success_not_below_A4": bool(a2_success >= method_summary["A4"]["final_test_pass_count"]),
    }
    paired_summary = {}
    for b in ("A0", "A4"):
        pairs = []
        for s in seeds:
            a, base = by_id.get(("A2", s)), by_id.get((b, s))
            if a is None or base is None:
                pairs.append({"seed": s, "upper_bound": math.inf, "certified_cheaper": False, "kind": "missing"})
            else:
                item = paired(a, base)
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
        "study": "ARC-AOS", "version": f"phase1_{stage}_v1", "stage": stage,
        "run_count": len(records), "seeds": seeds,
        "selected_cell": {"cell_width": by_id and next(iter(records))["cell_width"],
                          "family": next(iter(records))["family"]} if records else None,
        "method_summary": method_summary,
        "a2_final_test_successes": a2_success,
        "required_successes": min_success, "required_wins": min_wins,
        "relative_cost_threshold": threshold,
        "paired": paired_summary, "conditions": conditions,
        "decision": "PASS" if passed else "FAIL",
        "next_action": (
            "Run fresh 20-seed major confirmation unchanged." if passed and stage == "confirm" else
            "Run independent summary/Phase 2 planning." if passed and stage == "major" else
            "Freeze failed confirmation; record diagnostic follow-up separately; do not relax gates."),
    }


def sanitize(obj):
    if isinstance(obj, float) and (math.isinf(obj) or math.isnan(obj)):
        return "inf" if obj > 0 else ("-inf" if obj < 0 else "nan")
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    return obj


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["confirm", "major"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--archive", type=Path, default=None)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    archive, out = stage_dirs(args.stage, args.archive)
    archive.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    selected = load_selected_cell()
    data_path = prepare_data(config, args.stage, archive) if args.prepare else archive / "data" / f"{args.stage}.npz"
    if args.prepare:
        if (archive / "records").exists() and list((archive / "records").glob("*.json")):
            raise SystemExit("refusing to re-prepare after records exist")
        freeze = freeze_stage(config, args.stage, selected, archive, out)
        print(json.dumps({"prepared": True, "freeze": freeze}, indent=2), flush=True)
        return 0
    if not (out / "freeze.json").exists():
        raise SystemExit("stage freeze.json missing; run --prepare before learning")
    if args.workers != 1:
        raise SystemExit("confirmation stages are preregistered for 1 worker")
    tasks = build_tasks(config, args.stage, selected, archive, data_path)
    pending, records = [], []
    for task in tasks:
        rp = archive / "records" / f"{task['run_id']}.json"
        if args.resume and rp.exists():
            records.append(json.loads(rp.read_text()))
        else:
            pending.append(task)
    print(json.dumps({"stage": args.stage, "pending": len(pending), "existing": len(records),
                      "selected_cell": selected, "archive": str(archive)}), flush=True)
    started = time.time()
    for task in pending:
        rec = run_one(task)
        records.append(rec)
        print(json.dumps({"done": rec["run_id"], "status": rec["status"],
                          "hit": rec["first_hit_update"],
                          "test_pass": rec["final_test_pass"],
                          "cpu": round(rec["final_cpu"], 3),
                          "elapsed": round(time.time() - started, 1)}), flush=True)
    normal = [r for r in records if r.get("history")]
    if normal:
        write_public_tables(normal, out)
    if len(records) == len(tasks):
        result = sanitize(analyze_stage(records, config, args.stage))
        (out / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({"decision": result["decision"], "conditions": result["conditions"],
                          "method_summary": result["method_summary"]}), flush=True)
    return 0 if all(r["status"] == "ok" for r in records) and len(records) == len(tasks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
