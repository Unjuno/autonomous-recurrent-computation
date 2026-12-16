"""Post-run verification v2 for ARC-AOS Phase 1 v1 exploration.

v1 (src/phase1_verify.py, frozen in phase1_manifest.json before learning)
reported FAIL solely because its independent target formulas used a different
floating-point evaluation order from the runner:
``0.5*u**3`` vs ``0.5*u*u*u`` differ by at most 5.55e-17.  That failed v1
artifact is preserved verbatim as verification_v1_fail.{json,csv}.  This v2
keeps every check identical except that independently regenerated targets are
compared with a predeclared FP64 rounding tolerance of 1e-15 instead of exact
bit equality.  Raw input draws remain checked bit-exactly.  No frozen file is
edited and no model is trained here.
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import csv
import hashlib
import json
import math
import subprocess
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

from src.model import N_BASIS, basis, forward, loss_grad  # noqa: E402
from src.phase1_analyze import analyze, sanitize  # noqa: E402

EXP_OUT = ROOT / "experiments" / "phase_01_exploration"
DEFAULT_ARCHIVE = Path.home() / "ARC_Library" / "ARC_AOS_phase1_v1"
CONFIG_PATH = ROOT / "configs" / "phase1_v1.json"
MANIFEST_PATH = EXP_OUT / "phase1_manifest.json"
ACTIVE_TIMES = np.array([1, 3, 5], dtype=np.int64)
FAMILIES = ("polynomial", "nonpolynomial", "recurrent", "mixed")
METHODS = ("A0", "A1", "A2", "A3", "A4")


def text_hash(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def raw_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest_files() -> list[Path]:
    return [
        ROOT / "preregistration" / "PHASE1_V1.md",
        ROOT / "configs" / "phase1_v1.json",
        ROOT / "reports" / "DESIGN_AUDIT.md",
        ROOT / "reports" / "THEORY_AUDIT.md",
        ROOT / "src" / "model.py",
        ROOT / "src" / "model_selfcheck.py",
        ROOT / "src" / "verify_phase0.py",
        ROOT / "src" / "reference_capacity.py",
        ROOT / "src" / "phase1_runner.py",
        ROOT / "src" / "phase1_analyze.py",
        ROOT / "src" / "phase1_verify.py",
        REPO / "arc" / "core.py",
    ]


def freeze(config: dict, archive: Path) -> int:
    if list((archive / "records").glob("*.json")) if (archive / "records").exists() else []:
        raise SystemExit("refusing to freeze after run records exist")
    EXP_OUT.mkdir(parents=True, exist_ok=True)
    data_path = archive / "data" / "explore.npz"
    if not data_path.exists():
        raise SystemExit("generate the exploration dataset before freezing")
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        head = None
    manifest = {
        "study": "ARC-AOS", "version": "phase1_v1", "stage": "exploration",
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": "Freeze plan, config, engine, runner, verifier and data before task-learning launch",
        "repo_head_at_freeze": head,
        "hash_convention": "text files: SHA256 of bytes with CRLF normalized to LF; dataset: raw file bytes",
        "text_files": {str(p.relative_to(REPO)).replace("\\", "/"): text_hash(p)
                       for p in manifest_files()},
        "dataset": {"archive_relative_path": "data/explore.npz",
                    "sha256_raw": raw_hash(data_path),
                    "data_seed": int(config["data_seeds"]["explore"])},
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return 0


def independent_targets(raw: np.ndarray, family: str) -> np.ndarray:
    u, v = raw[:, 0], raw[:, 1]
    r_prev, r_curr = 0.5 * v, 0.5 * u
    rs = []
    for _ in range(6):
        r_next = 0.7 * r_curr + 0.2 * r_prev + 0.2 * r_curr * r_prev
        r_prev, r_curr = r_curr, r_next
        rs.append(r_next)
    if family == "polynomial":
        return np.column_stack([0.5 * u ** 2, 0.5 * u * v, 0.5 * u ** 3])
    if family == "nonpolynomial":
        return np.column_stack([0.5 * np.sin(np.pi * u), 0.5 * np.abs(v),
                                0.5 * u / (1.0 + v ** 2)])
    if family == "recurrent":
        return np.column_stack([rs[1], rs[3], rs[5]])
    if family == "mixed":
        return np.column_stack([0.5 * u ** 2, 0.5 * np.sin(np.pi * u), rs[5]])
    raise ValueError(family)


def nmse(pred: np.ndarray, target: np.ndarray, invvar: np.ndarray) -> np.ndarray:
    e = pred[:, ACTIVE_TIMES] - target
    return np.mean(e * e, axis=0) * invvar


def expected_w(width: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(width, width)))
    signs = np.where(np.diag(r) >= 0, 1.0, -1.0)
    return q * signs


def expected_c(method: str, width: int, seed: int) -> np.ndarray:
    if method in ("A0", "A4"):
        return np.zeros((0, N_BASIS))
    if method == "A1":
        return np.zeros((1, N_BASIS))
    if method == "A2":
        return np.zeros((width, N_BASIS))
    return np.random.default_rng(seed + 300000).normal(0.0, 0.05, (width, N_BASIS))


def load_checkpoint(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def run_verification(config: dict, archive: Path) -> int:
    from arc.core import rollout as original_rollout
    rows = []
    started = time.perf_counter()
    counter = {"n": 0}

    def check(name: str, ok: bool, details: str = "") -> None:
        rows.append({"check": name, "status": "PASS" if bool(ok) else "FAIL",
                     "details": details})

    # 1. Frozen manifest.
    if not MANIFEST_PATH.exists():
        check("manifest_exists", False, str(MANIFEST_PATH))
        return finish(rows, started)
    manifest = json.loads(MANIFEST_PATH.read_text())
    mismatch = []
    for rel, digest in manifest["text_files"].items():
        if text_hash(REPO / rel) != digest:
            mismatch.append(rel)
    check("manifest_text_hashes", not mismatch, ";".join(mismatch))
    data_path = archive / manifest["dataset"]["archive_relative_path"]
    check("manifest_dataset_hash", data_path.exists() and raw_hash(data_path) == manifest["dataset"]["sha256_raw"],
          str(data_path))

    # 2. Independent dataset regeneration.
    seed = int(config["data_seeds"]["explore"])
    raw = np.random.default_rng(seed).uniform(-1.0, 1.0, (4608, 2))
    with np.load(data_path, allow_pickle=False) as z:
        saved = {k: z[k] for k in z.files}
    splits = {"train": raw[:2048], "validation": raw[2048:2560], "test": raw[2560:]}
    dataset_errors = []
    for split, arr in splits.items():
        if not np.array_equal(saved[f"raw_{split}"], arr):
            dataset_errors.append(f"raw_{split}")
        for family in FAMILIES:
            tgt = independent_targets(arr, family)
            # Only floating-point evaluation order may differ (observed max
            # 5.55e-17); 1e-15 is fixed before this v2 is run.
            if not np.allclose(saved[f"{family}_{split}"], tgt, rtol=0.0, atol=1e-15):
                dataset_errors.append(f"{family}_{split}")
            invvar = 1.0 / independent_targets(raw[:2048], family).var(axis=0, ddof=0)
            if split == "train" and len(saved[f"{family}_train"]) != 2048:
                dataset_errors.append(f"train_size_{family}")
    check("dataset_independent_regeneration_tolerance_1e-15", not dataset_errors, ";".join(dataset_errors))
    check("dataset_split_disjoint",
          len({tuple(r) for r in raw[:2048]} & {tuple(r) for r in raw[2048:]}) == 0 and
          len({tuple(r) for r in raw[2048:2560]} & {tuple(r) for r in raw[2560:]}) == 0,
          "unique raw pair overlap test")
    invvars = {f: 1.0 / independent_targets(raw[:2048], f).var(axis=0, ddof=0) for f in FAMILIES}

    # 3. Run grid and records.
    record_paths = sorted((archive / "records").glob("*.json"))
    records = [json.loads(p.read_text()) for p in record_paths]
    expected_ids = set()
    for cw in config["widths"]:
        for method in config["methods"]:
            for family in config["families"]:
                for s in config["model_seeds"]["explore"]:
                    expected_ids.add(f"{method}_N{cw}_{family}_s{s}")
    actual_ids = {r["run_id"] for r in records}
    check("grid_exactly_180_runs", len(records) == 180 and actual_ids == expected_ids,
          f"records={len(records)} expected_ids={len(expected_ids)}")
    check("all_runs_completed_ok", all(r["status"] == "ok" and r["updates_completed"] == config["updates"] for r in records),
          ";".join(r["run_id"] + ":" + r["status"] for r in records if r["status"] != "ok"))
    by_id = {r["run_id"]: r for r in records}
    eval_updates = [int(v) for v in config["evaluation_updates"]]
    check("all_runs_have_27_checks",
          all([h["update"] for h in r["history"]] == eval_updates for r in records),
          f"eval_updates={len(eval_updates)}")
    missing_ckpt = []
    for r in records:
        for h in r["history"]:
            if not (archive / h["checkpoint"]).exists():
                missing_ckpt.append(h["checkpoint"])
    check("all_scheduled_checkpoints_exist", not missing_ckpt,
          f"missing={len(missing_ckpt)}")

    # 4. First-hit bookkeeping and timing monotonicity from records.
    bookkeeping_errors = []
    for r in records:
        passes = [h["update"] for h in r["history"] if h["val_gate"]]
        first = passes[0] if passes else None
        if r["first_hit_update"] != first:
            bookkeeping_errors.append(f"{r['run_id']}:first_hit")
        if first is not None:
            row = next(h for h in r["history"] if h["update"] == first)
            if abs(r["first_hit_cpu"] - row["cpu"]) > 1e-12 or abs(r["first_hit_wall"] - row["wall"]) > 1e-12:
                bookkeeping_errors.append(f"{r['run_id']}:hit_timing")
        lost = first is not None and any(not h["val_gate"] for h in r["history"] if h["update"] > first)
        if bool(r["lost_gate_after_hit"]) != lost:
            bookkeeping_errors.append(f"{r['run_id']}:lost_gate")
        if r["final_val_pass"] != r["history"][-1]["val_gate"]:
            bookkeeping_errors.append(f"{r['run_id']}:final_val_flag")
        for prefix in ("cpu", "wall"):
            vals = [h[prefix] for h in r["history"]]
            if any(b < a for a, b in zip(vals, vals[1:])):
                bookkeeping_errors.append(f"{r['run_id']}:{prefix}_not_monotone")
        if r["final_test_pass"] != bool(np.all(np.array(r["final_test_nmse"]) <= 0.01)):
            bookkeeping_errors.append(f"{r['run_id']}:final_test_flag")
    check("record_bookkeeping_and_timing", not bookkeeping_errors,
          ";".join(bookkeeping_errors[:10]))

    # 5. Initialization, exact shared W, A3 freezing, parameter counts.
    init_errors = []
    final_a3_errors = []
    param_errors = []
    initial_ckpts = {}
    for r in records:
        method, cw, width, family, seed = r["method"], int(r["cell_width"]), int(r["width"]), r["family"], int(r["seed"])
        matched = int(config["matched_widths"][str(cw)])
        if width != (matched if method == "A4" else cw):
            param_errors.append(f"{r['run_id']}:width")
        expected_params = width * width + (0 if method in ("A0", "A3", "A4") else (8 if method == "A1" else 8 * width))
        if r["trainable_parameters"] != expected_params:
            param_errors.append(f"{r['run_id']}:params")
        init = load_checkpoint(archive / r["initial_checkpoint"])
        initial_ckpts[r["run_id"]] = init
        if int(init["update"]) != 0:
            init_errors.append(f"{r['run_id']}:update")
        if not np.allclose(init["w"], expected_w(width, seed), rtol=0, atol=2e-15):
            init_errors.append(f"{r['run_id']}:w")
        exp_c = expected_c(method, width, seed)
        if init["c"].shape != exp_c.shape or not np.allclose(init["c"], exp_c, rtol=0, atol=1e-15):
            init_errors.append(f"{r['run_id']}:c")
        if method == "A3":
            final = load_checkpoint(archive / r["final_checkpoint"])
            if not np.array_equal(init["c"], final["c"]):
                final_a3_errors.append(r["run_id"])
    for cw in config["widths"]:
        for seed in config["model_seeds"]["explore"]:
            ref = initial_ckpts.get(f"A0_N{cw}_polynomial_s{seed}")
            if ref is None:
                continue
            for method in ("A1", "A2", "A3"):
                for family in FAMILIES:
                    other = initial_ckpts[f"{method}_N{cw}_{family}_s{seed}"]
                    if not np.array_equal(ref["w"], other["w"]):
                        init_errors.append(f"shared_W:{method}_N{cw}_{family}_s{seed}")
    check("initialization_exact_and_shared_W", not init_errors, ";".join(init_errors[:10]))
    check("A3_coefficients_frozen_exact", not final_a3_errors, ";".join(final_a3_errors[:10]))
    check("parameter_counts_and_A4_widths", not param_errors, ";".join(param_errors[:10]))

    # 6. Checkpoint replay: final val/test, first-hit val, baseline-vs-engine.
    replay_errors = []
    baseline_errors = []
    for r in records:
        method, width, family = r["method"], int(r["width"]), r["family"]
        raw_va, raw_te, raw_tr = splits["validation"], splits["test"], splits["train"]
        y_va = independent_targets(raw_va, family)
        y_te = independent_targets(raw_te, family)
        inv = invvars[family]

        def emb(raw_split):
            x = np.zeros((len(raw_split), width))
            x[:, 0] = 0.5 * raw_split[:, 0]
            x[:, 1] = 0.5 * raw_split[:, 1]
            return x

        final = load_checkpoint(archive / r["final_checkpoint"])
        w, c = final["w"], final["c"]
        p_va = forward(emb(raw_va), w, c, 6, method)
        va = nmse(p_va, y_va, inv)
        p_te = forward(emb(raw_te), w, c, 6, method)
        te = nmse(p_te, y_te, inv)
        if not np.allclose(va, r["final_val_nmse"], rtol=1e-7, atol=1e-10):
            replay_errors.append(f"{r['run_id']}:final_val")
        if not np.allclose(te, r["final_test_nmse"], rtol=1e-7, atol=1e-10):
            replay_errors.append(f"{r['run_id']}:final_test")
        if method in ("A0", "A4"):
            po = original_rollout(emb(raw_va), w, 6)
            if not np.allclose(po, p_va, rtol=1e-12, atol=1e-14):
                baseline_errors.append(f"{r['run_id']}:baseline_forward_mismatch")
        if r["first_hit_update"] is not None:
            hit_path = archive / "checkpoints" / r["run_id"] / f"{r['first_hit_update']:05d}.npz"
            hit = load_checkpoint(hit_path)
            p_hit = forward(emb(raw_va), hit["w"], hit["c"], 6, method)
            hit_va = nmse(p_hit, y_va, inv)
            row = next(h for h in r["history"] if h["update"] == r["first_hit_update"])
            if not np.allclose(hit_va, row["val_nmse"], rtol=1e-7, atol=1e-10):
                replay_errors.append(f"{r['run_id']}:hit_val_mismatch")
            if not np.all(hit_va <= 0.01):
                replay_errors.append(f"{r['run_id']}:hit_gate_fail")
            if method == "A3" and not np.array_equal(hit["c"], initial_ckpts[r["run_id"]]["c"]):
                final_a3_errors.append(f"{r['run_id']}:hit_c_changed")
            if r["first_hit_update"] > 0:
                if r["first_hit_update"] != min(u for u in eval_updates if u > 0):
                    # The immediately previous scheduled checkpoint should have failed
                    # for the first scheduled pass, except a pass at update 0.
                    prev_u = max(u for u in eval_updates if u < r["first_hit_update"])
                    prev_row = next(h for h in r["history"] if h["update"] == prev_u)
                    if prev_row["val_gate"]:
                        replay_errors.append(f"{r['run_id']}:previous_checkpoint_also_passed")
    check("checkpoint_replay_final_and_first_hit", not replay_errors, ";".join(replay_errors[:10]))
    check("baseline_matches_original_core_forward", not baseline_errors, ";".join(baseline_errors[:10]))

    # 7. Recompute selection from records and compare saved files.
    result = sanitize(analyze(records, config))
    saved_selection = json.loads((EXP_OUT / "selection.json").read_text())
    saved_analysis = json.loads((EXP_OUT / "analysis.json").read_text())
    sel_ok = (
        saved_selection["exploratory_gate"] == result["exploratory_gate"] and
        saved_selection["selected_cell"] == result["selected_cell"] and
        len(saved_selection["candidates"]) == len(result["candidates"]) and
        saved_analysis["method_summary"] == result["method_summary"]
    )
    if sel_ok:
        for saved_c, new_c in zip(saved_selection["candidates"], result["candidates"]):
            if (saved_c["cell_width"], saved_c["family"], saved_c["eligible"],
                    saved_c["conditions"], saved_c["ranking_key"]) != (
                    new_c["cell_width"], new_c["family"], new_c["eligible"],
                    new_c["conditions"], json.loads(json.dumps(new_c["ranking_key"]))):
                sel_ok = False
                break
    check("selection_recomputed_matches", sel_ok,
          f"gate={result['exploratory_gate']} selected={result['selected_cell']}")

    return finish(rows, started, extra={
        "run_count": len(records),
        "selection_recomputed": {
            "exploratory_gate": result["exploratory_gate"],
            "selected_cell": result["selected_cell"]},
        "dataset_sha256_raw": raw_hash(data_path),
        "task_training_performed_by_verifier": False,
    })


def finish(rows: list[dict], started: float, extra: dict | None = None) -> int:
    status = "PASS" if rows and all(r["status"] == "PASS" for r in rows) else "FAIL"
    EXP_OUT.mkdir(parents=True, exist_ok=True)
    with (EXP_OUT / "verification.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["check", "status", "details"])
        writer.writeheader()
        writer.writerows(rows)
    payload = {"study": "ARC-AOS", "version": "phase1_v1", "stage": "exploration",
               "status": status, "checks": len(rows),
               "failed": [r for r in rows if r["status"] == "FAIL"],
               "seconds": time.perf_counter() - started,
               "numpy": np.__version__, "precision": "float64"}
    if extra:
        payload.update(extra)
    (EXP_OUT / "verification.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    return 0 if status == "PASS" else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    archive = args.archive.resolve()
    if args.freeze:
        return freeze(config, archive)
    return run_verification(config, archive)


if __name__ == "__main__":
    raise SystemExit(main())
