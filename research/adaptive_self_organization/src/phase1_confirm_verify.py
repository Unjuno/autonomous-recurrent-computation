"""Independent consistency verification for ARC-AOS confirmation stages."""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.model import forward  # noqa: E402
from src.phase1_runner import CONFIG_PATH, FAMILIES, METHODS  # noqa: E402
from src.phase1_confirm import STAGES, analyze_stage, sanitize, stage_dirs  # noqa: E402
from src.phase1_verify import (  # noqa: E402
    expected_c, expected_w, independent_targets, load_checkpoint, nmse, raw_hash, text_hash,
)


def run_verify(stage: str, archive: Path, out: Path, config: dict) -> int:
    started = time.perf_counter()
    rows = []

    def check(name, ok, details=""):
        rows.append({"check": name, "status": "PASS" if bool(ok) else "FAIL", "details": details})

    def finish(extra=None):
        status = "PASS" if rows and all(r["status"] == "PASS" for r in rows) else "FAIL"
        with (out / "verification.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["check", "status", "details"])
            w.writeheader()
            w.writerows(rows)
        payload = {"study": "ARC-AOS", "version": f"phase1_{stage}_v1", "stage": stage,
                   "status": status, "checks": len(rows),
                   "failed": [r for r in rows if r["status"] == "FAIL"],
                   "seconds": time.perf_counter() - started, "numpy": np.__version__,
                   "precision": "float64", "task_training_performed_by_verifier": False}
        if extra:
            payload.update(extra)
        (out / "verification.json").write_text(json.dumps(payload, indent=2) + "\n")
        print(json.dumps(payload), flush=True)
        return 0 if status == "PASS" else 1

    freeze_path = out / "freeze.json"
    if not freeze_path.exists():
        check("freeze_exists", False, str(freeze_path))
        return finish()
    freeze = json.loads(freeze_path.read_text())
    mism = [rel for rel, h in freeze["text_files"].items() if text_hash(REPO / rel) != h]
    check("freeze_text_hashes", not mism, ";".join(mism))
    check("freeze_selection_hash", text_hash(ROOT / "experiments" / "phase_01_exploration" / "selection.json") == freeze["exploration_selection_sha256"])
    data_path = archive / "data" / f"{stage}.npz"
    check("freeze_dataset_hash", data_path.exists() and raw_hash(data_path) == freeze["dataset_sha256_raw"])

    seed = int(config["data_seeds"][STAGES[stage]["dataseed_key"]])
    raw = np.random.default_rng(seed).uniform(-1.0, 1.0, (4608, 2))
    with np.load(data_path, allow_pickle=False) as z:
        saved = {k: z[k] for k in z.files}
    splits = {"train": raw[:2048], "validation": raw[2048:2560], "test": raw[2560:]}
    ds_errors = []
    for split, arr in splits.items():
        if not np.array_equal(saved[f"raw_{split}"], arr):
            ds_errors.append(f"raw_{split}")
        for family in FAMILIES:
            if not np.array_equal(saved[f"{family}_{split}"], independent_targets(arr, family)):
                ds_errors.append(f"{family}_{split}")
    check("dataset_independent_regeneration", not ds_errors, ";".join(ds_errors))
    check("dataset_seed_fresh_different_from_explore",
          not np.array_equal(independent_targets(raw[:2048], "polynomial"),
                             independent_targets(np.random.default_rng(int(config["data_seeds"]["explore"]))
                                                 .uniform(-1.0, 1.0, (4608, 2))[:2048], "polynomial")),
          "fresh raw draw differs")
    invvars = {f: 1.0 / independent_targets(raw[:2048], f).var(axis=0, ddof=0) for f in FAMILIES}

    records = [json.loads(p.read_text()) for p in sorted((archive / "records").glob("*.json"))]
    seeds = [int(s) for s in freeze["model_seeds"]]
    selected = freeze["selected_cell"]
    cw, family = int(selected["cell_width"]), selected["family"]
    matched = int(config["matched_widths"][str(cw)])
    expected_ids = {f"{m}_N{cw}_{family}_s{s}" for m in METHODS for s in seeds}
    actual_ids = {r["run_id"] for r in records}
    check("grid_exact", len(records) == len(expected_ids) and actual_ids == expected_ids,
          f"records={len(records)} expected={len(expected_ids)}")
    check("all_runs_ok_cap", all(r["status"] == "ok" and r["updates_completed"] == config["updates"] for r in records))
    eval_updates = [int(v) for v in config["evaluation_updates"]]
    check("all_runs_27_checks", all([h["update"] for h in r["history"]] == eval_updates for r in records))
    missing = [h["checkpoint"] for r in records for h in r["history"] if not (archive / h["checkpoint"]).exists()]
    check("all_checkpoints_exist", not missing, f"missing={len(missing)}")

    bk = []
    for r in records:
        passes = [h["update"] for h in r["history"] if h["val_gate"]]
        first = passes[0] if passes else None
        if r["first_hit_update"] != first:
            bk.append(f"{r['run_id']}:first_hit")
        if first is not None:
            row = next(h for h in r["history"] if h["update"] == first)
            if abs(r["first_hit_cpu"] - row["cpu"]) > 1e-12 or abs(r["first_hit_wall"] - row["wall"]) > 1e-12:
                bk.append(f"{r['run_id']}:hit_timing")
        if r["final_val_pass"] != r["history"][-1]["val_gate"]:
            bk.append(f"{r['run_id']}:final_val")
        if r["final_test_pass"] != bool(np.all(np.array(r["final_test_nmse"]) <= 0.01)):
            bk.append(f"{r['run_id']}:final_test")
        for prefix in ("cpu", "wall"):
            vals = [h[prefix] for h in r["history"]]
            if any(b < a for a, b in zip(vals, vals[1:])):
                bk.append(f"{r['run_id']}:{prefix}_monotone")
    check("record_bookkeeping_and_timing", not bk, ";".join(bk[:10]))

    init_ckpts = {}
    init_err, a3_err, param_err = [], [], []
    for r in records:
        m, width, s = r["method"], int(r["width"]), int(r["seed"])
        if r["family"] != family or int(r["cell_width"]) != cw:
            param_err.append(f"{r['run_id']}:cell")
        if width != (matched if m == "A4" else cw):
            param_err.append(f"{r['run_id']}:width")
        ep = width * width + (0 if m in ("A0", "A3", "A4") else (8 if m == "A1" else 8 * width))
        if r["trainable_parameters"] != ep:
            param_err.append(f"{r['run_id']}:params")
        init = load_checkpoint(archive / r["initial_checkpoint"])
        init_ckpts[r["run_id"]] = init
        if not np.allclose(init["w"], expected_w(width, s), rtol=0, atol=2e-15):
            init_err.append(f"{r['run_id']}:w")
        ec = expected_c(m, width, s)
        if init["c"].shape != ec.shape or not np.allclose(init["c"], ec, rtol=0, atol=1e-15):
            init_err.append(f"{r['run_id']}:c")
        if m == "A3":
            final = load_checkpoint(archive / r["final_checkpoint"])
            if not np.array_equal(init["c"], final["c"]):
                a3_err.append(r["run_id"])
    for s in seeds:
        ref = init_ckpts.get(f"A0_N{cw}_{family}_s{s}")
        if ref is None:
            continue
        for m in ("A1", "A2", "A3"):
            if not np.array_equal(ref["w"], init_ckpts[f"{m}_N{cw}_{family}_s{s}"]["w"]):
                init_err.append(f"shared_W:{m}_s{s}")
    check("initialization_exact_and_shared_W", not init_err, ";".join(init_err[:10]))
    check("A3_coefficients_frozen_exact", not a3_err, ";".join(a3_err[:10]))
    check("parameter_counts_and_widths", not param_err, ";".join(param_err[:10]))

    replay, base_err = [], []
    from arc.core import rollout as original_rollout
    raw_va, raw_te = splits["validation"], splits["test"]
    y_va = independent_targets(raw_va, family)
    y_te = independent_targets(raw_te, family)
    inv = invvars[family]
    for r in records:
        m, width = r["method"], int(r["width"])

        def emb(raw_split):
            x = np.zeros((len(raw_split), width))
            x[:, 0] = 0.5 * raw_split[:, 0]
            x[:, 1] = 0.5 * raw_split[:, 1]
            return x

        final = load_checkpoint(archive / r["final_checkpoint"])
        p_va = forward(emb(raw_va), final["w"], final["c"], 6, m)
        p_te = forward(emb(raw_te), final["w"], final["c"], 6, m)
        va = nmse(p_va, y_va, inv)
        te = nmse(p_te, y_te, inv)
        if not np.allclose(va, r["final_val_nmse"], rtol=1e-7, atol=1e-10):
            replay.append(f"{r['run_id']}:final_val")
        if not np.allclose(te, r["final_test_nmse"], rtol=1e-7, atol=1e-10):
            replay.append(f"{r['run_id']}:final_test")
        if m in ("A0", "A4"):
            po = original_rollout(emb(raw_va), final["w"], 6)
            if not np.allclose(po, p_va, rtol=1e-12, atol=1e-14):
                base_err.append(f"{r['run_id']}:baseline_forward")
        if r["first_hit_update"] is not None:
            hit = load_checkpoint(archive / "checkpoints" / r["run_id"] / f"{r['first_hit_update']:05d}.npz")
            hit_va = nmse(forward(emb(raw_va), hit["w"], hit["c"], 6, m), y_va, inv)
            row = next(h for h in r["history"] if h["update"] == r["first_hit_update"])
            if not np.allclose(hit_va, row["val_nmse"], rtol=1e-7, atol=1e-10) or not np.all(hit_va <= 0.01):
                replay.append(f"{r['run_id']}:hit")
            if m == "A3" and not np.array_equal(hit["c"], init_ckpts[r["run_id"]]["c"]):
                a3_err.append(f"{r['run_id']}:hit_c")
    check("checkpoint_replay_final_and_first_hit", not replay, ";".join(replay[:10]))
    check("baseline_matches_original_core_forward", not base_err, ";".join(base_err[:10]))
    check("A3_coefficients_frozen_including_hits", not a3_err, ";".join(a3_err[:10]))

    result = sanitize(analyze_stage(records, config, stage))
    saved = json.loads((out / "analysis.json").read_text())
    ok = (saved["decision"] == result["decision"] and saved["conditions"] == result["conditions"]
          and saved["method_summary"] == result["method_summary"]
          and json.dumps(saved["paired"], sort_keys=True) == json.dumps(result["paired"], sort_keys=True))
    check("analysis_recomputed_matches", ok,
          f"decision={result['decision']} conditions={result['conditions']}")
    return finish({"run_count": len(records), "decision_recomputed": result["decision"],
                   "selected_cell": {"cell_width": cw, "family": family}})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["confirm", "major"])
    parser.add_argument("--archive", type=Path, default=None)
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    archive, out = stage_dirs(args.stage, args.archive)
    return run_verify(args.stage, archive.resolve(), out, config)


if __name__ == "__main__":
    raise SystemExit(main())
