"""ARC-AOS Phase 1 kernel v1 runner: K1 local-cubic implementation study.

Separate preregistered version with its own frozen plan/config/run counter.
The mathematical model, tasks, optimizer, schedules, thresholds and selection
rules are identical to Phase 1 v1.  Only the adaptive-spline evaluation path
changes: A1/A2/A3 training and full-split evaluation use
``src/model_kernel_v1.py`` (local-support piecewise-cubic kernel K1), while
A0/A4 use the unchanged original ``arc/core.py`` and fixed diagnostics use the
unchanged dense-basis ``src/model.py`` for all methods.

The original Phase 1 v1 verdict (FAIL) and diagnostic v1 are untouched.  This
study is not a rescue of v1 and its results are implementation-specific.
"""
from __future__ import annotations

import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arc.core import (  # noqa: E402
    AdamState as OriginalAdamState,
    adam_update as original_adam_update,
    loss_grad as original_loss_grad,
    rollout as original_rollout,
)
from src.model import N_BASIS, forward as dense_forward  # noqa: E402
from src.model_kernel_v1 import forward as kernel_forward  # noqa: E402
from src.model_kernel_v1 import loss_grad as kernel_loss_grad  # noqa: E402

VERSION = "phase1_kernel_v1"
CONFIG_PATH = ROOT / "configs" / "phase1_kernel_v1.json"
FAMILIES = ("polynomial", "nonpolynomial", "recurrent", "mixed")
METHODS = ("A0", "A1", "A2", "A3", "A4")
OUT_TIMES = (2, 4, 6)
ACTIVE_TIMES = np.array([1, 3, 5], dtype=np.int64)
HORIZON = 6
GATE = 0.01
DIAG_ROWS = 32
ROOT_ARCHIVE = Path.home() / "ARC_Library" / "ARC_AOS_phase1_kernel_v1"
EXP_OUT = ROOT / "experiments" / "phase_01_kernel_v1"
MANIFEST_PATH = EXP_OUT / "kernel_manifest.json"
STAGES = ("explore", "confirm", "major")


def text_hash(path: Path) -> str:
    """SHA256 with CRLF normalized to LF for repository text files."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def raw_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


def family_targets(raw: np.ndarray, family: str) -> np.ndarray:
    """Frozen target formulas.  Shapes: raw [n,2] -> targets [n,3]."""
    u, v = raw[:, 0], raw[:, 1]
    old, current = 0.5 * v, 0.5 * u
    values = []
    for _ in range(6):
        nxt = 0.7 * current + 0.2 * old + 0.2 * current * old
        old, current = current, nxt
        values.append(current)
    if family == "polynomial":
        out = [0.5 * u * u, 0.5 * u * v, 0.5 * u * u * u]
    elif family == "nonpolynomial":
        out = [0.5 * np.sin(np.pi * u), 0.5 * np.abs(v),
               0.5 * u / (1.0 + v * v)]
    elif family == "recurrent":
        out = [values[1], values[3], values[5]]
    elif family == "mixed":
        out = [0.5 * u * u, 0.5 * np.sin(np.pi * u), values[5]]
    else:
        raise ValueError(f"unknown family {family!r}")
    return np.column_stack(out)


def embed(raw: np.ndarray, width: int) -> np.ndarray:
    x = np.zeros((len(raw), width), dtype=np.float64)
    x[:, 0] = 0.5 * raw[:, 0]
    x[:, 1] = 0.5 * raw[:, 1]
    return x


def make_stage_data(config: dict, stage: str, root_archive: Path) -> Path:
    """Generate (if needed) and verify one stage dataset from its frozen seed."""
    path = root_archive / "data" / f"{stage}.npz"
    seed = int(config["data_seeds"][stage])
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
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
    data = dict(np.load(path, allow_pickle=False))
    if int(data["seed"]) != seed:
        raise ValueError(f"{stage} dataset seed mismatch")
    for family in FAMILIES:
        for split in ("train", "validation", "test"):
            expected = family_targets(data[f"raw_{split}"], family)
            if not np.array_equal(expected, data[f"{family}_{split}"]):
                raise ValueError(f"{stage} dataset target mismatch: {family}/{split}")
    return path


def verify_manifest(config: dict, stage: str, data_path: Path) -> dict:
    if not MANIFEST_PATH.exists():
        raise SystemExit("frozen kernel_manifest.json missing; refusing to run learning")
    manifest = json.loads(MANIFEST_PATH.read_text())
    if manifest.get("version") != VERSION:
        raise SystemExit("manifest version mismatch")
    for rel, expected in manifest["text_files"].items():
        path = REPO / rel
        if not path.exists():
            raise SystemExit(f"frozen text file missing: {rel}")
        if text_hash(path) != expected:
            raise SystemExit(f"frozen text hash mismatch: {rel}")
    ds = manifest["datasets"].get(stage)
    if ds is None:
        raise SystemExit(f"stage dataset not frozen: {stage}")
    if raw_hash(data_path) != ds["sha256_raw"]:
        raise SystemExit(f"frozen dataset hash mismatch: {stage}")
    if int(config["data_seeds"][stage]) != int(ds["data_seed"]):
        raise SystemExit(f"frozen dataset seed mismatch: {stage}")
    return manifest


def initial_w(width: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(width, width)))
    signs = np.where(np.diag(r) >= 0, 1.0, -1.0)
    return q * signs


def initial_c(kind: str, width: int, seed: int) -> np.ndarray:
    if kind in ("A0", "A4"):
        return np.zeros((0, N_BASIS), dtype=np.float64)
    if kind == "A1":
        return np.zeros((1, N_BASIS), dtype=np.float64)
    if kind == "A2":
        return np.zeros((width, N_BASIS), dtype=np.float64)
    if kind == "A3":
        rng = np.random.default_rng(seed + 300000)
        return rng.normal(0.0, 0.05, (width, N_BASIS))
    raise ValueError(kind)


def nmse_outputs(pred: np.ndarray, target: np.ndarray, invvar: np.ndarray) -> np.ndarray:
    residual = pred[:, ACTIVE_TIMES] - target
    return np.mean(residual * residual, axis=0) * invvar


def rng_state_json(rng: np.random.Generator) -> str:
    return json.dumps(rng.bit_generator.state, sort_keys=True, separators=(",", ":"))


def save_checkpoint(path: Path, update: int, w: np.ndarray, c: np.ndarray,
                    opt: dict, rng: np.random.Generator) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "update": np.array(update, dtype=np.int64),
        "w": w,
        "c": c,
        "rng_state": np.array(rng_state_json(rng)),
    }
    for name, value in opt["arrays"].items():
        payload[name] = value
    payload["adam_step"] = np.array(opt["step"], dtype=np.int64)
    np.savez_compressed(path, **payload)


def adaptive_adam(w: np.ndarray, c: np.ndarray, opt: dict,
                  grad_w: np.ndarray, grad_c: np.ndarray | None,
                  update_c: bool) -> tuple[np.ndarray, np.ndarray]:
    """Joint trainable-gradient norm clip 1 and bias-corrected Adam."""
    arrays = [grad_w.ravel()]
    if update_c:
        arrays.append(grad_c.ravel())
    sq = sum(float(np.dot(a, a)) for a in arrays)
    norm = math.sqrt(sq)
    if not math.isfinite(norm):
        raise FloatingPointError("non-finite joint gradient norm")
    scale = min(1.0, 1.0 / max(norm, 1e-12))
    g_w = grad_w * scale
    t = opt["step"] + 1
    m_w = 0.9 * opt["arrays"]["m_w"] + 0.1 * g_w
    v_w = 0.999 * opt["arrays"]["v_w"] + 0.001 * g_w * g_w
    new_w = w - 0.001 * (m_w / (1.0 - 0.9 ** t)) / (
        np.sqrt(v_w / (1.0 - 0.999 ** t)) + 1e-8)
    opt["arrays"]["m_w"], opt["arrays"]["v_w"] = m_w, v_w
    new_c = c
    if update_c:
        g_c = grad_c * scale
        m_c = 0.9 * opt["arrays"]["m_c"] + 0.1 * g_c
        v_c = 0.999 * opt["arrays"]["v_c"] + 0.001 * g_c * g_c
        new_c = c - 0.001 * (m_c / (1.0 - 0.9 ** t)) / (
            np.sqrt(v_c / (1.0 - 0.999 ** t)) + 1e-8)
        opt["arrays"]["m_c"], opt["arrays"]["v_c"] = m_c, v_c
    opt["step"] = t
    return new_w, new_c, norm


def diagnostics_forward(x32: np.ndarray, w: np.ndarray, c: np.ndarray,
                        kind: str, invvar: np.ndarray,
                        target32: np.ndarray) -> tuple[dict, np.ndarray]:
    """Fixed 32-validation-row diagnostics using frozen dense forward semantics."""
    pred, cache = dense_forward(x32, w, c, HORIZON, kind, return_cache=True)
    z = cache["preactivations"]
    slope = cache["activation_derivatives"]
    states = cache["states"][1:]
    basis_values = cache["basis"]
    active_basis = np.mean(np.abs(basis_values) > 1e-12, axis=(0, 1, 2))
    diag = {
        "z_abs_max": float(np.max(np.abs(z))),
        "inside3_frac": float(np.mean(np.abs(z) < 3.0)),
        "inside15_frac": float(np.mean(np.abs(z) < 1.5)),
        "slope_min": float(np.min(slope)),
        "slope_max": float(np.max(slope)),
        "slope_neg_frac": float(np.mean(slope < 0.0)),
        "state_abs_max": float(np.max(np.abs(states))),
        "basis_active": [float(v) for v in active_basis],
        "probe_nmse": [float(v) for v in nmse_outputs(pred, target32, invvar)],
    }
    if c.shape[0] > 0:
        if c.shape[0] == 1:
            row_norms = np.array([float(np.linalg.norm(c[0]))])
        else:
            row_norms = np.linalg.norm(c, axis=1)
        diag["coef_l2_total"] = float(np.linalg.norm(c))
        diag["coef_row_l2_max"] = float(np.max(row_norms))
        diag["coef_row_l2_mean"] = float(np.mean(row_norms))
        diag["coef_active_rows"] = int(np.sum(row_norms > 1e-12))
        diag["coef_min"] = float(np.min(c))
        diag["coef_max"] = float(np.max(c))
    else:
        diag["coef_l2_total"] = 0.0
        diag["coef_row_l2_max"] = 0.0
        diag["coef_row_l2_mean"] = 0.0
        diag["coef_active_rows"] = 0
        diag["coef_min"] = 0.0
        diag["coef_max"] = 0.0
    return diag, pred


def evaluate_split(x: np.ndarray, target: np.ndarray, invvar: np.ndarray,
                   w: np.ndarray, c: np.ndarray, kind: str):
    if kind in ("A0", "A4"):
        pred = original_rollout(x, w, HORIZON)
    else:
        pred = kernel_forward(x, w, c, HORIZON, kind)
    return nmse_outputs(pred, target, invvar)


def run_one(task: dict) -> dict:
    """Execute one preregistered run (same timing definition as Phase 1 v1)."""
    config = task["config"]
    stage = task["stage"]
    method = task["method"]
    cell_width = int(task["cell_width"])
    width = int(task["width"])
    family = task["family"]
    seed = int(task["seed"])
    stage_archive = Path(task["archive"])
    data_path = Path(task["data_path"])
    run_id = task["run_id"]
    checkpoints_dir = stage_archive / "checkpoints" / run_id
    record_path = stage_archive / "records" / f"{run_id}.json"
    updates = int(config["updates"])
    batch = int(config["optimizer"]["batch"])
    eval_updates = [int(v) for v in config["evaluation_updates"]]
    eval_set = set(eval_updates)
    lr = float(config["optimizer"]["learning_rate"])

    cpu0 = time.process_time()
    wall0 = time.perf_counter()
    wall_start_unix = time.time()
    history: list[dict] = []
    first_hit_update = None
    first_hit_cpu = None
    first_hit_wall = None
    lost_gate_after_hit = False
    last_gate_state = None
    status = "ok"
    failure_reason = None
    last_complete_update = 0
    last_checkpoint = None
    clip_steps = 0
    grad_norm_sum = 0.0
    grad_norm_max = 0.0
    initial_checkpoint = None
    final_checkpoint = None
    final_test_nmse = None
    final_train_nmse = None
    final_val_nmse = None
    final_gate = False
    w = None
    c = None
    rng = None
    opt = None

    try:
        # Per-run loading and initialization are inside the timed interval.
        loaded = np.load(data_path, allow_pickle=False)
        raw_train = loaded["raw_train"]
        raw_validation = loaded["raw_validation"]
        raw_test = loaded["raw_test"]
        y_train = loaded[f"{family}_train"]
        y_validation = loaded[f"{family}_validation"]
        y_test = loaded[f"{family}_test"]
        invvar = 1.0 / y_train.var(axis=0, ddof=0)
        x_train = embed(raw_train, width)
        x_validation = embed(raw_validation, width)
        x_test = embed(raw_test, width)
        w = initial_w(width, seed)
        c = initial_c(method, width, seed)
        rng = np.random.default_rng(seed + 900000)
        if method in ("A0", "A4"):
            opt = {"arrays": {}, "step": 0, "original": OriginalAdamState.zeros(w)}
        elif method in ("A1", "A2"):
            opt = {"arrays": {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w),
                              "m_c": np.zeros_like(c), "v_c": np.zeros_like(c)},
                   "step": 0}
        elif method == "A3":
            opt = {"arrays": {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w)},
                   "step": 0}
        else:
            raise ValueError(method)

        def snapshot(update: int) -> Path:
            path = checkpoints_dir / f"{update:05d}.npz"
            if method in ("A0", "A4"):
                save_opt = {"arrays": {"original_m_w": opt["original"].m,
                                       "original_v_w": opt["original"].v},
                            "step": int(opt["original"].step)}
                save_checkpoint(path, update, w, c, save_opt, rng)
            else:
                save_checkpoint(path, update, w, c,
                                {"arrays": opt["arrays"], "step": int(opt["step"])}, rng)
            return path

        def evaluate_check(update: int) -> dict:
            nonlocal first_hit_update, first_hit_cpu, first_hit_wall
            nonlocal lost_gate_after_hit, last_gate_state, last_checkpoint
            nonlocal final_test_nmse, final_train_nmse, final_val_nmse, final_gate
            tr_nmse = evaluate_split(x_train, y_train, invvar, w, c, method)
            va_nmse = evaluate_split(x_validation, y_validation, invvar, w, c, method)
            if not (np.all(np.isfinite(tr_nmse)) and np.all(np.isfinite(va_nmse))):
                raise FloatingPointError("non-finite train/validation evaluation")
            gate = bool(np.all(va_nmse <= GATE))
            diag, _ = diagnostics_forward(
                x_validation[:DIAG_ROWS], w, c, method, invvar, y_validation[:DIAG_ROWS])
            ckpt = snapshot(update)
            cpu = time.process_time() - cpu0
            wall = time.perf_counter() - wall0
            row = {
                "run_id": run_id, "update": update, "cpu": cpu, "wall": wall,
                "train_loss": float(np.mean(tr_nmse)),
                "train_nmse": [float(v) for v in tr_nmse],
                "val_nmse": [float(v) for v in va_nmse],
                "val_mean": float(np.mean(va_nmse)),
                "val_gate": gate,
                "checkpoint": str(ckpt.relative_to(stage_archive)),
                "diagnostics": diag,
            }
            history.append(row)
            last_checkpoint = str(ckpt.relative_to(stage_archive))
            last_gate_state = gate
            if update == 0:
                nonlocal initial_checkpoint
                initial_checkpoint = last_checkpoint
            if update == updates:
                nonlocal final_checkpoint
                final_checkpoint = last_checkpoint
                final_train_nmse = [float(v) for v in tr_nmse]
                final_val_nmse = [float(v) for v in va_nmse]
                final_gate = gate
                te_nmse = evaluate_split(x_test, y_test, invvar, w, c, method)
                if not np.all(np.isfinite(te_nmse)):
                    raise FloatingPointError("non-finite final test evaluation")
                final_test_nmse = [float(v) for v in te_nmse]
            if gate and first_hit_update is None:
                first_hit_update = update
                first_hit_cpu = cpu
                first_hit_wall = wall
            elif first_hit_update is not None and not gate:
                lost_gate_after_hit = True
            return row

        evaluate_check(0)
        last_complete_update = 0
        for step in range(1, updates + 1):
            idx = rng.integers(0, len(x_train), batch)
            xb = x_train[idx]
            yb = y_train[idx]
            if method in ("A0", "A4"):
                loss, grad = original_loss_grad(xb, yb, w, HORIZON, ACTIVE_TIMES, invvar)
                norm = float(np.linalg.norm(grad))
                if not math.isfinite(float(loss)) or not math.isfinite(norm):
                    raise FloatingPointError("non-finite baseline loss or gradient")
                w, new_state = original_adam_update(
                    w, opt["original"], grad, lr=lr, clip=1.0)
                opt["original"] = new_state
                opt["step"] = new_state.step
            else:
                if method == "A3":
                    loss, gw, gc = kernel_loss_grad(
                        xb, yb, w, c, HORIZON, ACTIVE_TIMES, invvar, method,
                        compute_grad_c=False)
                    w, c_new, norm = adaptive_adam(w, c, opt, gw, None, False)
                    c = c_new
                elif method == "A1":
                    loss, gw, gc = kernel_loss_grad(
                        xb, yb, w, c, HORIZON, ACTIVE_TIMES, invvar, method)
                    w, c, norm = adaptive_adam(w, c, opt, gw, gc, True)
                elif method == "A2":
                    loss, gw, gc = kernel_loss_grad(
                        xb, yb, w, c, HORIZON, ACTIVE_TIMES, invvar, method)
                    w, c, norm = adaptive_adam(w, c, opt, gw, gc, True)
                else:
                    raise ValueError(method)
                if not math.isfinite(float(loss)):
                    raise FloatingPointError("non-finite adaptive loss")
                if not (np.all(np.isfinite(w)) and np.all(np.isfinite(c))):
                    raise FloatingPointError("non-finite parameters after update")
                if method == "A3" and gc.shape != c.shape:
                    raise AssertionError("A3 gradient shape changed")
            if not math.isfinite(norm):
                raise FloatingPointError("non-finite gradient norm")
            grad_norm_sum += norm
            grad_norm_max = max(grad_norm_max, norm)
            if norm > 1.0:
                clip_steps += 1
            last_complete_update = step
            if step in eval_set:
                evaluate_check(step)
        if final_checkpoint is None:
            raise RuntimeError("final checkpoint was not produced")
        status = "ok"
    except Exception as error:
        status = "numerical_failure" if isinstance(error, (FloatingPointError, ValueError, OverflowError)) else "runner_failure"
        failure_reason = f"{type(error).__name__}: {error}"
        try:
            if w is not None and c is not None and rng is not None and opt is not None:
                path = checkpoints_dir / "failure.npz"
                if method in ("A0", "A4"):
                    save_opt = {"arrays": {"original_m_w": opt["original"].m,
                                           "original_v_w": opt["original"].v},
                                "step": int(opt["original"].step)}
                else:
                    save_opt = {"arrays": opt["arrays"], "step": int(opt["step"])}
                save_checkpoint(path, last_complete_update, w, c, save_opt, rng)
                last_checkpoint = str(path.relative_to(stage_archive))
        except Exception:
            pass
    cpu_end = time.process_time() - cpu0
    wall_end = time.perf_counter() - wall0
    wall_end_unix = time.time()

    record = {
        "run_id": run_id, "stage": stage, "method": method, "cell_width": cell_width,
        "width": width, "family": family, "seed": seed,
        "status": status, "failure_reason": failure_reason,
        "updates_completed": last_complete_update, "updates_cap": updates,
        "first_hit_update": first_hit_update, "first_hit_cpu": first_hit_cpu,
        "first_hit_wall": first_hit_wall,
        "final_cpu": cpu_end, "final_wall": wall_end,
        "lost_gate_after_hit": lost_gate_after_hit,
        "final_scheduled_gate": last_gate_state,
        "final_train_nmse": final_train_nmse, "final_val_nmse": final_val_nmse,
        "final_test_nmse": final_test_nmse,
        "final_val_pass": bool(final_val_nmse is not None and
                               np.all(np.isfinite(final_val_nmse)) and
                               np.all(np.array(final_val_nmse) <= GATE)),
        "final_test_pass": bool(final_test_nmse is not None and
                                np.all(np.isfinite(final_test_nmse)) and
                                np.all(np.array(final_test_nmse) <= GATE)),
        "initial_checkpoint": initial_checkpoint,
        "final_checkpoint": final_checkpoint, "last_checkpoint": last_checkpoint,
        "clip_steps": clip_steps, "clip_fraction": clip_steps / max(last_complete_update, 1),
        "grad_norm_mean": grad_norm_sum / max(last_complete_update, 1),
        "grad_norm_max": grad_norm_max,
        "trainable_parameters": int(width * width + (
            0 if method in ("A0", "A3", "A4") else (8 if method == "A1" else 8 * width))),
        "stored_fixed_coefficients": int(c.size),
        "history": history,
        "wall_start_unix": wall_start_unix, "wall_end_unix": wall_end_unix,
        "process_pid": os.getpid(),
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "platform": platform.platform(), "precision": "float64",
            "blas_threads": 1, "backend": "NumPy CPU BLAS + K1 local cubic kernel",
        },
        "protocol": f"ARC-AOS Phase 1 kernel v1 {stage}",
        "implementation_version": VERSION,
    }
    record_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = record_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(record_path)
    return record


def selected_cell_for_stage(stage: str) -> dict | None:
    if stage == "explore":
        return None
    if stage == "confirm":
        selection_path = EXP_OUT / "explore_selection.json"
        if not selection_path.exists():
            raise SystemExit("explore_selection.json missing; confirmation not authorized")
        selection = json.loads(selection_path.read_text())
        if selection.get("exploratory_gate") != "PASS" or not selection.get("selected_cell"):
            raise SystemExit("exploration gate did not PASS; confirmation is not authorized")
        return selection["selected_cell"]
    if stage == "major":
        confirm_path = EXP_OUT / "confirm_analysis.json"
        if not confirm_path.exists():
            raise SystemExit("confirm_analysis.json missing; major confirmation not authorized")
        confirm = json.loads(confirm_path.read_text())
        if confirm.get("decision") != "PASS" or not confirm.get("selected_cell"):
            raise SystemExit("confirmation did not PASS; major confirmation is not authorized")
        return confirm["selected_cell"]
    raise ValueError(stage)


def stages_for_config(config: dict, stage: str):
    if stage == "explore":
        return config["widths"], config["families"], [int(s) for s in config["model_seeds"]["explore"]]
    if stage == "confirm":
        selected = selected_cell_for_stage("confirm")
        return [int(selected["cell_width"])], [selected["family"]], [int(s) for s in config["model_seeds"]["confirm"]]
    if stage == "major":
        selected = selected_cell_for_stage("major")
        return [int(selected["cell_width"])], [selected["family"]], [int(s) for s in config["model_seeds"]["major"]]
    raise ValueError(stage)


def build_tasks(config: dict, stage: str, root_archive: Path, data_path: Path) -> tuple[list[dict], dict | None]:
    selected = selected_cell_for_stage(stage)
    widths, families, seeds = stages_for_config(config, stage)
    stage_archive = root_archive / stage
    tasks = []
    for cell_width in widths:
        matched_width = int(config["matched_widths"][str(cell_width)])
        for method in config["methods"]:
            width = matched_width if method == "A4" else int(cell_width)
            for family in families:
                for seed in seeds:
                    tasks.append({
                        "config": config, "stage": stage, "method": method,
                        "cell_width": int(cell_width), "width": width,
                        "family": family, "seed": int(seed),
                        "archive": str(stage_archive), "data_path": str(data_path),
                        "run_id": f"{method}_N{cell_width}_{family}_s{seed}",
                    })
    tasks.sort(key=lambda t: (-t["width"], t["method"], t["family"], t["seed"]))
    return tasks, selected


def environment_record(config: dict, stage: str, workers: int, root_archive: Path) -> dict:
    import scipy
    from threadpoolctl import threadpool_info
    return {
        "study": "ARC-AOS", "phase": "phase_01_kernel_v1", "version": VERSION,
        "stage": stage, "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version, "executable": sys.executable,
        "platform": platform.platform(), "processor": platform.processor(),
        "cpu_count": os.cpu_count(), "gpu": "not used",
        "numpy": np.__version__, "scipy": scipy.__version__,
        "blas": threadpool_info(), "precision": "float64",
        "batch": 32, "horizon": HORIZON, "workers": workers,
        "threads_per_worker": 1, "backend": "NumPy CPU BLAS; K1 local cubic kernel",
        "config_sha256": sha256_file(CONFIG_PATH),
        "model_py_sha256": sha256_file(ROOT / "src" / "model.py"),
        "kernel_py_sha256": sha256_file(ROOT / "src" / "model_kernel_v1.py"),
        "runner_sha256": sha256_file(Path(__file__)),
        "core_sha256": sha256_file(REPO / "arc" / "core.py"),
        "archive": str(root_archive), "stage_archive": str(root_archive / stage),
        "timing_note": ("Per-process CPU from before per-run data loading through "
                        "completed scheduled checkpoint serialization; final test "
                        "excluded; concurrent wall times are not isolated benchmarks."),
    }


def write_public_tables(records: list[dict], out_dir: Path, stage: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = sorted(records, key=lambda r: (
        ["14", "28", "56"].index(str(r["cell_width"])), r["method"],
        FAMILIES.index(r["family"]), r["seed"]))
    history_rows = []
    flat_rows = []
    for r in records:
        flat = {k: v for k, v in r.items() if k not in ("history", "environment")}
        for key in ("final_train_nmse", "final_val_nmse", "final_test_nmse"):
            vals = flat.pop(key)
            for j in range(3):
                flat[f"{key}_{j}"] = None if vals is None else vals[j]
        flat["final_val_pass"] = int(flat["final_val_pass"])
        flat["final_test_pass"] = int(flat["final_test_pass"])
        flat["lost_gate_after_hit"] = int(flat["lost_gate_after_hit"])
        flat_rows.append(flat)
        for h in r["history"]:
            d = h["diagnostics"]
            history_rows.append({
                "run_id": r["run_id"], "stage": stage, "method": r["method"],
                "cell_width": r["cell_width"], "actual_width": r["width"],
                "family": r["family"], "seed": r["seed"], "update": h["update"],
                "cpu": h["cpu"], "wall": h["wall"],
                "train_loss": h["train_loss"],
                "train_nmse_0": h["train_nmse"][0],
                "train_nmse_1": h["train_nmse"][1],
                "train_nmse_2": h["train_nmse"][2],
                "val_nmse_0": h["val_nmse"][0],
                "val_nmse_1": h["val_nmse"][1],
                "val_nmse_2": h["val_nmse"][2],
                "val_mean": h["val_mean"], "val_gate": int(h["val_gate"]),
                "checkpoint": h["checkpoint"],
                "diag_z_abs_max": d["z_abs_max"],
                "diag_inside3_frac": d["inside3_frac"],
                "diag_inside15_frac": d["inside15_frac"],
                "diag_slope_min": d["slope_min"],
                "diag_slope_max": d["slope_max"],
                "diag_slope_neg_frac": d["slope_neg_frac"],
                "diag_state_abs_max": d["state_abs_max"],
                "diag_basis_active": "|".join(f"{v:.6g}" for v in d["basis_active"]),
                "diag_coef_l2_total": d["coef_l2_total"],
                "diag_coef_row_l2_max": d["coef_row_l2_max"],
                "diag_coef_row_l2_mean": d["coef_row_l2_mean"],
                "diag_coef_active_rows": d["coef_active_rows"],
                "diag_coef_min": d["coef_min"], "diag_coef_max": d["coef_max"],
            })
    def write_csv(path: Path, rows: list[dict]) -> None:
        if not rows:
            return
        fields = list(rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    prefix = "" if stage == "explore" else f"{stage}_"
    write_csv(out_dir / f"{prefix}runs.csv", flat_rows)
    write_csv(out_dir / f"{prefix}histories.csv", history_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, default="explore")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--archive", type=Path, default=ROOT_ARCHIVE)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=None,
                        help="Run only the first N tasks (engineering/debug use; not a full stage).")
    args = parser.parse_args()
    config = load_config()
    if config.get("version") != VERSION:
        raise SystemExit("unexpected config version")
    if args.workers is None:
        workers = int(config["exploration_workers"] if args.stage == "explore"
                      else config["confirmation_workers"])
    else:
        workers = args.workers
    if workers < 1:
        raise SystemExit("workers must be positive")
    root_archive = args.archive.resolve()
    root_archive.mkdir(parents=True, exist_ok=True)
    EXP_OUT.mkdir(parents=True, exist_ok=True)
    data_path = root_archive / "data" / f"{args.stage}.npz"
    verify_manifest(config, args.stage, data_path)
    env = environment_record(config, args.stage, workers, root_archive)
    env_path = root_archive / f"environment_{args.stage}.json"
    if not env_path.exists():
        env_path.write_text(json.dumps(env, indent=2) + "\n")
    tasks, selected = build_tasks(config, args.stage, root_archive, data_path)
    stage_archive = root_archive / args.stage
    stage_archive.mkdir(parents=True, exist_ok=True)
    if args.limit is not None:
        tasks = tasks[: args.limit]
    pending = []
    records = []
    for task in tasks:
        record_path = stage_archive / "records" / f"{task['run_id']}.json"
        if args.resume and record_path.exists():
            records.append(json.loads(record_path.read_text()))
        else:
            pending.append(task)
    print(json.dumps({"stage": args.stage, "selected_cell": selected,
                      "pending": len(pending), "existing": len(records),
                      "workers": workers, "archive": str(stage_archive)}), flush=True)
    started = time.time()
    if pending:
        if workers == 1:
            for task in pending:
                rec = run_one(task)
                records.append(rec)
                print(json.dumps({"done": rec["run_id"], "status": rec["status"],
                                  "hit": rec["first_hit_update"],
                                  "cpu": round(rec["final_cpu"], 3),
                                  "elapsed": round(time.time() - started, 1)}), flush=True)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(run_one, task): task for task in pending}
                for fut in concurrent.futures.as_completed(futures):
                    task = futures[fut]
                    try:
                        rec = fut.result()
                    except Exception as error:
                        rec = {
                            "run_id": task["run_id"], "stage": args.stage,
                            "method": task["method"],
                            "cell_width": task["cell_width"], "width": task["width"],
                            "family": task["family"], "seed": task["seed"],
                            "status": "infrastructure_failure",
                            "failure_reason": f"{type(error).__name__}: {error}",
                            "traceback": traceback.format_exc(),
                            "history": [], "first_hit_update": None,
                            "first_hit_cpu": None, "first_hit_wall": None,
                            "final_cpu": None, "final_wall": None,
                            "final_train_nmse": None, "final_val_nmse": None,
                            "final_test_nmse": None, "final_val_pass": False,
                            "final_test_pass": False, "lost_gate_after_hit": False,
                            "initial_checkpoint": None, "final_checkpoint": None,
                            "last_checkpoint": None, "updates_completed": 0,
                        }
                        record_path = stage_archive / "records" / f"{task['run_id']}.json"
                        record_path.parent.mkdir(parents=True, exist_ok=True)
                        record_path.write_text(json.dumps(rec, indent=2) + "\n")
                    records.append(rec)
                    print(json.dumps({"done": rec["run_id"], "status": rec["status"],
                                      "hit": rec["first_hit_update"],
                                      "cpu": None if rec["final_cpu"] is None else round(rec["final_cpu"], 3),
                                      "elapsed": round(time.time() - started, 1)}), flush=True)
    normal = [r for r in records if r.get("history")]
    if normal:
        write_public_tables(normal, EXP_OUT, args.stage)
    print(json.dumps({"stage": args.stage, "completed_or_existing": len(records),
                      "elapsed": round(time.time() - started, 1),
                      "statuses": {s: sum(1 for r in records if r["status"] == s)
                                   for s in sorted({r["status"] for r in records})}}), flush=True)
    return 0 if all(r["status"] == "ok" for r in records) and len(records) == len(tasks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
