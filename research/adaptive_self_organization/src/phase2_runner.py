"""ARC-AOS Phase 2 aggregation pilot v1 runner (prototype tying).

New separately preregistered version with its own frozen plan/config/run
counter.  Stage base models are ordinary A2 K1 local-cubic models (width 56,
6000 Adam updates).  Each base model is then compressed post-training to five
paired fusion arms (NONE/SHAPE/CAUSAL/RESOURCE/COMBINED) with fixed prototype
assignments and 2000 joint Adam updates at the same fusion budget.  All
architecture, task, optimizer, metric, retention, resource and gate rules are
fixed in ``configs/phase2_fusion_v1.json`` and ``preregistration/PHASE2_FUSION_V1.md``.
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

from src.model import N_BASIS, basis as dense_basis  # noqa: E402
from src.model_kernel_v1 import forward as kernel_forward  # noqa: E402
from src.model_kernel_v1 import loss_grad as kernel_loss_grad  # noqa: E402
from src.model_prototype_v1 import forward as proto_forward  # noqa: E402
from src.model_prototype_v1 import loss_grad as proto_loss_grad  # noqa: E402

VERSION = "phase2_fusion_v1"
CONFIG_PATH = ROOT / "configs" / "phase2_fusion_v1.json"
MANIFEST_PATH = ROOT / "experiments" / "phase_02_fusion_v1" / "phase2_manifest.json"
ROOT_ARCHIVE = Path.home() / "ARC_Library" / "ARC_AOS_phase2_fusion_v1"
EXP_OUT = ROOT / "experiments" / "phase_02_fusion_v1"
FAMILIES = ("polynomial", "nonpolynomial", "recurrent", "mixed")
ARMS = ("NONE", "SHAPE", "CAUSAL", "RESOURCE", "COMBINED")
STAGES = ("explore", "confirm", "major")
WIDTH = 56
HORIZON = 6
ACTIVE_TIMES = np.array([1, 3, 5], dtype=np.int64)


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
    """Frozen target formulas; raw [n,2] -> targets [n,3]."""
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
        raise SystemExit("frozen phase2_manifest.json missing; refusing to run learning")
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


def initial_c_a2(width: int) -> np.ndarray:
    return np.zeros((width, N_BASIS), dtype=np.float64)


def nmse_outputs(pred: np.ndarray, target: np.ndarray, invvar: np.ndarray) -> np.ndarray:
    residual = pred[:, ACTIVE_TIMES] - target
    return np.mean(residual * residual, axis=0) * invvar


def rng_state_json(rng: np.random.Generator) -> str:
    return json.dumps(rng.bit_generator.state, sort_keys=True, separators=(",", ":"))


def save_checkpoint(path: Path, update: int, w: np.ndarray, params: dict,
                    opt: dict, rng: np.random.Generator) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "update": np.array(update, dtype=np.int64),
        "w": w,
        "rng_state": np.array(rng_state_json(rng)),
    }
    for name, value in params.items():
        payload[name] = value
    for name, value in opt["arrays"].items():
        payload[name] = value
    payload["adam_step"] = np.array(opt["step"], dtype=np.int64)
    np.savez_compressed(path, **payload)


def adam_update(w: np.ndarray, params: dict, opt: dict,
                grad_w: np.ndarray, grad_params: dict, lr: float,
                beta1: float, beta2: float, eps: float) -> tuple[np.ndarray, dict, float]:
    """Joint trainable-gradient norm clip 1 and bias-corrected Adam."""
    arrays = [grad_w.ravel()]
    for key in sorted(grad_params):
        arrays.append(grad_params[key].ravel())
    sq = sum(float(np.dot(a, a)) for a in arrays)
    norm = math.sqrt(sq)
    if not math.isfinite(norm):
        raise FloatingPointError("non-finite joint gradient norm")
    scale = min(1.0, 1.0 / max(norm, 1e-12))
    g_w = grad_w * scale
    t = opt["step"] + 1
    m_w = beta1 * opt["arrays"]["m_w"] + (1.0 - beta1) * g_w
    v_w = beta2 * opt["arrays"]["v_w"] + (1.0 - beta2) * g_w * g_w
    new_w = w - lr * (m_w / (1.0 - beta1 ** t)) / (
        np.sqrt(v_w / (1.0 - beta2 ** t)) + eps)
    opt["arrays"]["m_w"], opt["arrays"]["v_w"] = m_w, v_w
    new_params = {}
    for key in sorted(grad_params):
        g_p = grad_params[key] * scale
        m_p = beta1 * opt["arrays"][f"m_{key}"] + (1.0 - beta1) * g_p
        v_p = beta2 * opt["arrays"][f"v_{key}"] + (1.0 - beta2) * g_p * g_p
        new_params[key] = params[key] - lr * (m_p / (1.0 - beta1 ** t)) / (
            np.sqrt(v_p / (1.0 - beta2 ** t)) + eps)
        opt["arrays"][f"m_{key}"], opt["arrays"][f"v_{key}"] = m_p, v_p
    opt["step"] = t
    return new_w, new_params, norm


def pairwise_euclidean(vectors: np.ndarray) -> np.ndarray:
    """Euclidean distance matrix between rows of ``vectors``."""
    v = np.asarray(vectors, dtype=np.float64)
    diff = v[:, None, :] - v[None, :, :]
    d = np.sqrt(np.sum(diff * diff, axis=2))
    np.fill_diagonal(d, 0.0)
    return d


def normalize_distance(d: np.ndarray) -> np.ndarray:
    """Scale a symmetric distance matrix by its maximum off-diagonal entry."""
    out = np.array(d, dtype=np.float64, copy=True)
    np.fill_diagonal(out, 0.0)
    n = out.shape[0]
    if n <= 1:
        return np.zeros_like(out)
    mask = ~np.eye(n, dtype=bool)
    max_off = float(np.max(out[mask]))
    if max_off == 0.0:
        return np.zeros_like(out)
    return out / max_off


def average_linkage_clusters(dist: np.ndarray, k: int) -> list[list[int]]:
    """Deterministic agglomerative average-linkage clusters until k remain.

    Clusters are keyed by their smallest original neuron index; tied minimal
    distances are resolved by row-major smallest (lower key, upper key).
    """
    n = int(dist.shape[0])
    if k < 1 or k > n:
        raise ValueError("invalid cluster count")
    if k == n:
        return [[i] for i in range(n)]
    d = np.asarray(dist, dtype=np.float64).copy()
    np.fill_diagonal(d, 0.0)
    active = list(range(n))
    sizes = {i: 1 for i in active}
    members = {i: [i] for i in active}
    while len(active) > k:
        best = None
        for ai in range(len(active)):
            a = active[ai]
            for bi in range(ai + 1, len(active)):
                b = active[bi]
                val = float(d[a, b])
                if best is None or val < best[0]:
                    best = (val, a, b)
        if best is None:
            raise RuntimeError("average linkage found no pair")
        _, a, b = best
        na, nb = sizes[a], sizes[b]
        for c in active:
            if c == a or c == b:
                continue
            merged = (na * d[a, c] + nb * d[b, c]) / (na + nb)
            d[a, c] = merged
            d[c, a] = merged
        members[a].extend(members[b])
        members[a] = sorted(members[a])
        sizes[a] = na + nb
        active.remove(b)
        del members[b]
        d[a, a] = 0.0
    clusters = sorted((sorted(members[a]) for a in active), key=lambda m: m[0])
    return clusters


def compute_shape_vectors(base_c: np.ndarray, config: dict) -> np.ndarray:
    lo, hi = [float(v) for v in config["shape_grid_range"]]
    grid = np.linspace(lo, hi, int(config["shape_grid_points"]), dtype=np.float64)
    basis_values, _ = dense_basis(grid)
    # Rows are neurons, columns are correction values on the grid.
    return base_c @ basis_values.T


def compute_causal_profiles(base_w: np.ndarray, base_c: np.ndarray,
                            x_val: np.ndarray, y_val: np.ndarray,
                            invvar: np.ndarray) -> np.ndarray:
    """Per-neuron validation NMSE increase under ablating only its row to zero."""
    width = base_c.shape[0]
    pred_base = kernel_forward(x_val, base_w, base_c, HORIZON, "A2")
    base_nmse = nmse_outputs(pred_base, y_val, invvar)
    if not np.all(np.isfinite(base_nmse)):
        raise FloatingPointError("non-finite base validation NMSE for causal profile")
    profiles = np.empty((width, 3), dtype=np.float64)
    c_abl = base_c.copy()
    for i in range(width):
        row = c_abl[i].copy()
        c_abl[i] = 0.0
        pred = kernel_forward(x_val, base_w, c_abl, HORIZON, "A2")
        profiles[i] = nmse_outputs(pred, y_val, invvar) - base_nmse
        c_abl[i] = row
    if not np.all(np.isfinite(profiles)):
        raise FloatingPointError("non-finite causal contribution profile")
    return profiles


def prototype_initialization(arm: str, base_w: np.ndarray, base_c: np.ndarray,
                             x_val: np.ndarray, y_val: np.ndarray,
                             invvar: np.ndarray, config: dict):
    """Deterministic fixed assignment and prototype initialization for an arm."""
    width = base_c.shape[0]
    k_target = int(config["prototype_count"])
    if arm == "NONE":
        assign = np.arange(width, dtype=np.int64)
        proto = base_c.copy()
        clusters = [[i] for i in range(width)]
    elif arm == "RESOURCE":
        if width != 2 * k_target:
            raise ValueError("RESOURCE pairing expects width == 2*prototype_count")
        clusters = [[j, j + k_target] for j in range(k_target)]
        assign = np.zeros(width, dtype=np.int64)
        for k, members in enumerate(clusters):
            assign[members] = k
        proto = np.stack([base_c[members].mean(axis=0) for members in clusters])
    else:
        dist = None
        if arm in ("SHAPE", "COMBINED"):
            shape_vecs = compute_shape_vectors(base_c, config)
            dist_shape = pairwise_euclidean(shape_vecs)
            dist = dist_shape
        if arm in ("CAUSAL", "COMBINED"):
            profiles = compute_causal_profiles(base_w, base_c, x_val, y_val, invvar)
            dist_causal = pairwise_euclidean(profiles)
            if arm == "COMBINED":
                dist = 0.5 * (normalize_distance(dist_shape)
                              + normalize_distance(dist_causal))
            else:
                dist = dist_causal
        if dist is None:
            raise ValueError(arm)
        clusters = average_linkage_clusters(dist, k_target)
        assign = np.zeros(width, dtype=np.int64)
        for k, members in enumerate(clusters):
            assign[members] = k
        proto = np.stack([base_c[members].mean(axis=0) for members in clusters])
    if proto.shape != ((width if arm == "NONE" else k_target), N_BASIS):
        raise RuntimeError("prototype shape mismatch")
    if assign.dtype != np.int64 or not np.all((assign >= 0) & (assign < proto.shape[0])):
        raise RuntimeError("invalid prototype assignment")
    if not (np.all(np.isfinite(proto)) and np.all(np.isfinite(assign))):
        raise FloatingPointError("non-finite prototype initialization")
    return assign, proto, clusters


def retention_nmse(pred: np.ndarray, base_pred: np.ndarray,
                   base_train_var: np.ndarray) -> np.ndarray:
    residual = pred[:, ACTIVE_TIMES] - base_pred[:, ACTIVE_TIMES]
    return np.mean(residual * residual, axis=0) / base_train_var


def success_components(task_nmse, retention, reduction: float, config: dict) -> dict:
    if task_nmse is None or retention is None or reduction is None:
        return {
            "finite": False, "task_pass": False, "retention_pass": False,
            "resource_pass": False, "success": False,
        }
    task = np.asarray(task_nmse, dtype=np.float64)
    ret = np.asarray(retention, dtype=np.float64)
    finite = bool(np.all(np.isfinite(task)) and np.all(np.isfinite(ret))
                  and math.isfinite(float(reduction)))
    task_pass = bool(finite and np.all(task <= float(config["task_nmse_gate"])))
    ret_pass = bool(finite and np.all(ret <= float(config["old_retention_nmse_threshold"])))
    res_pass = bool(finite and float(reduction) >= float(config["min_activation_resource_reduction"]))
    return {
        "finite": finite, "task_pass": task_pass, "retention_pass": ret_pass,
        "resource_pass": res_pass,
        "success": bool(finite and task_pass and ret_pass and res_pass),
    }


def _base_environment(config: dict, stage: str, root_archive: Path) -> dict:
    return {
        "python": platform.python_version(), "numpy": np.__version__,
        "platform": platform.platform(), "precision": "float64",
        "blas_threads": 1, "backend": "NumPy CPU BLAS + K1 local cubic kernel",
        "stage": stage, "archive": str(root_archive), "config_version": config["version"],
    }


def _base_record_path(root_archive: Path, stage: str, run_id: str) -> Path:
    return root_archive / stage / "base" / "records" / f"{run_id}.json"


def _fusion_record_path(root_archive: Path, stage: str, run_id: str) -> Path:
    return root_archive / stage / "fusion" / "records" / f"{run_id}.json"


def run_base(task: dict) -> dict:
    config = task["config"]
    stage = task["stage"]
    family = task["family"]
    seed = int(task["seed"])
    width = int(task["width"])
    root_archive = Path(task["archive"])
    data_path = Path(task["data_path"])
    run_id = task["run_id"]
    stage_archive = root_archive / stage
    checkpoints_dir = stage_archive / "base" / "checkpoints" / run_id
    record_path = _base_record_path(root_archive, stage, run_id)
    updates = int(config["base_updates"])
    batch = int(config["optimizer"]["batch"])
    eval_updates = [int(v) for v in config["base_evaluation_updates"]]
    eval_set = set(eval_updates)
    opt_cfg = config["optimizer"]
    lr = float(opt_cfg["learning_rate"])
    beta1 = float(opt_cfg["beta1"])
    beta2 = float(opt_cfg["beta2"])
    eps = float(opt_cfg["epsilon"])

    cpu0 = time.process_time()
    wall0 = time.perf_counter()
    wall_start_unix = time.time()
    history: list[dict] = []
    status = "ok"
    failure_reason = None
    last_complete_update = 0
    last_checkpoint = None
    initial_checkpoint = None
    final_checkpoint = None
    final_train_nmse = None
    final_val_nmse = None
    final_test_nmse = None
    final_train_output_variance = None
    clip_steps = 0
    grad_norm_sum = 0.0
    grad_norm_max = 0.0
    w = None
    c = None
    rng = None
    opt = None

    try:
        data = np.load(data_path, allow_pickle=False)
        raw_train = data["raw_train"]
        raw_validation = data["raw_validation"]
        raw_test = data["raw_test"]
        y_train = data[f"{family}_train"]
        y_validation = data[f"{family}_validation"]
        y_test = data[f"{family}_test"]
        invvar = 1.0 / y_train.var(axis=0, ddof=0)
        x_train = embed(raw_train, width)
        x_validation = embed(raw_validation, width)
        x_test = embed(raw_test, width)
        w = initial_w(width, seed)
        c = initial_c_a2(width)
        rng = np.random.default_rng(seed + int(config["rng_offsets"]["base_batch"]))
        opt = {
            "arrays": {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w),
                       "m_c": np.zeros_like(c), "v_c": np.zeros_like(c)},
            "step": 0,
        }

        def snapshot(update: int) -> Path:
            path = checkpoints_dir / f"{update:05d}.npz"
            save_checkpoint(path, update, w, {"c": c}, opt, rng)
            return path

        def evaluate_check(update: int) -> None:
            nonlocal initial_checkpoint, final_checkpoint, last_checkpoint
            nonlocal final_train_nmse, final_val_nmse, final_test_nmse
            nonlocal final_train_output_variance
            tr_nmse = nmse_outputs(
                kernel_forward(x_train, w, c, HORIZON, "A2"), y_train, invvar)
            va_nmse = nmse_outputs(
                kernel_forward(x_validation, w, c, HORIZON, "A2"), y_validation, invvar)
            if not (np.all(np.isfinite(tr_nmse)) and np.all(np.isfinite(va_nmse))):
                raise FloatingPointError("non-finite base train/validation evaluation")
            ckpt = snapshot(update)
            rel_ckpt = str(ckpt.relative_to(stage_archive)).replace("\\", "/")
            cpu = time.process_time() - cpu0
            wall = time.perf_counter() - wall0
            row = {
                "run_id": run_id, "update": update, "cpu": cpu, "wall": wall,
                "train_loss": float(np.mean(tr_nmse)),
                "train_nmse": [float(v) for v in tr_nmse],
                "val_nmse": [float(v) for v in va_nmse],
                "val_mean": float(np.mean(va_nmse)),
                "val_gate": bool(np.all(va_nmse <= float(config["task_nmse_gate"]))),
                "checkpoint": rel_ckpt,
            }
            history.append(row)
            last_checkpoint = rel_ckpt
            if update == 0:
                initial_checkpoint = rel_ckpt
            if update == updates:
                final_checkpoint = rel_ckpt
                final_train_nmse = [float(v) for v in tr_nmse]
                final_val_nmse = [float(v) for v in va_nmse]
                te_nmse = nmse_outputs(
                    kernel_forward(x_test, w, c, HORIZON, "A2"), y_test, invvar)
                if not np.all(np.isfinite(te_nmse)):
                    raise FloatingPointError("non-finite base final test evaluation")
                final_test_nmse = [float(v) for v in te_nmse]
                base_pred_train_active = kernel_forward(
                    x_train, w, c, HORIZON, "A2")[:, ACTIVE_TIMES]
                var = np.var(base_pred_train_active, axis=0, ddof=0)
                if not (np.all(np.isfinite(var)) and np.all(var > 0.0)):
                    raise FloatingPointError("non-positive/non-finite base training output variance")
                final_train_output_variance = [float(v) for v in var]

        evaluate_check(0)
        last_complete_update = 0
        for step in range(1, updates + 1):
            idx = rng.integers(0, len(x_train), batch)
            xb = x_train[idx]
            yb = y_train[idx]
            loss, gw, gc = kernel_loss_grad(
                xb, yb, w, c, HORIZON, ACTIVE_TIMES, invvar, "A2")
            if not math.isfinite(float(loss)):
                raise FloatingPointError("non-finite base loss")
            w, params, norm = adam_update(
                w, {"c": c}, opt, gw, {"c": gc}, lr, beta1, beta2, eps)
            c = params["c"]
            if not (np.all(np.isfinite(w)) and np.all(np.isfinite(c))):
                raise FloatingPointError("non-finite base parameters after update")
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
            raise RuntimeError("base final checkpoint was not produced")
        status = "ok"
    except Exception as error:
        status = ("numerical_failure"
                  if isinstance(error, (FloatingPointError, ValueError, OverflowError))
                  else "runner_failure")
        failure_reason = f"{type(error).__name__}: {error}"
        try:
            if w is not None and c is not None and rng is not None and opt is not None:
                path = checkpoints_dir / "failure.npz"
                save_checkpoint(path, last_complete_update, w, {"c": c}, opt, rng)
                last_checkpoint = str(path.relative_to(stage_archive)).replace("\\", "/")
        except Exception:
            pass
    cpu_end = time.process_time() - cpu0
    wall_end = time.perf_counter() - wall0
    wall_end_unix = time.time()

    record = {
        "record_type": "base", "run_id": run_id, "stage": stage, "arm": None,
        "method": "A2", "width": width, "family": family, "seed": seed,
        "status": status, "failure_reason": failure_reason,
        "updates_completed": last_complete_update,
        "updates_cap": updates,
        "final_cpu": cpu_end, "final_wall": wall_end,
        "final_train_nmse": final_train_nmse,
        "final_val_nmse": final_val_nmse,
        "final_test_nmse": final_test_nmse,
        "final_train_output_variance": final_train_output_variance,
        "final_val_pass": bool(final_val_nmse is not None and
                               np.all(np.array(final_val_nmse) <= float(config["task_nmse_gate"]))),
        "final_test_pass": bool(final_test_nmse is not None and
                                np.all(np.array(final_test_nmse) <= float(config["task_nmse_gate"]))),
        "initial_checkpoint": initial_checkpoint,
        "final_checkpoint": final_checkpoint,
        "last_checkpoint": last_checkpoint,
        "clip_steps": clip_steps,
        "clip_fraction": clip_steps / max(last_complete_update, 1),
        "grad_norm_mean": grad_norm_sum / max(last_complete_update, 1),
        "grad_norm_max": grad_norm_max,
        "trainable_parameters": int(width * width + width * N_BASIS),
        "stored_fixed_coefficients": int(width * N_BASIS),
        "history": history,
        "wall_start_unix": wall_start_unix, "wall_end_unix": wall_end_unix,
        "process_pid": os.getpid(),
        "environment": _base_environment(config, stage, root_archive),
        "protocol": f"ARC-AOS Phase 2 aggregation pilot v1 {stage} base",
        "implementation_version": VERSION,
    }
    record_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = record_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(record_path)
    return record


def _fusion_placeholder(task: dict, status: str, reason: str) -> dict:
    config = task["config"]
    arm = task["arm"]
    width = int(task["width"])
    k = width if arm == "NONE" else int(config["prototype_count"])
    base_shape = width * N_BASIS
    arm_shape = k * N_BASIS
    reduction = 1.0 - arm_shape / base_shape
    base_bytes = base_shape * 8
    arm_bytes = base_bytes if arm == "NONE" else arm_shape * 8 + width
    record = {
        "record_type": "fusion", "run_id": task["run_id"], "stage": task["stage"],
        "arm": arm, "method": "A2", "width": width, "family": task["family"],
        "seed": int(task["seed"]), "base_run_id": task["base_run_id"],
        "base_checkpoint": None, "status": status, "failure_reason": reason,
        "updates_completed": 0, "updates_cap": int(config["fusion_updates"]),
        "prototype_count": k, "assignment": None, "cluster_sizes": None,
        "activation_shape_parameters_base": base_shape,
        "activation_shape_parameters": arm_shape,
        "activation_shape_parameter_reduction": reduction,
        "stored_activation_metadata_bytes_base": base_bytes,
        "stored_activation_metadata_bytes": arm_bytes,
        "stored_activation_metadata_reduction": (0.0 if arm == "NONE"
                                                  else 1.0 - arm_bytes / base_bytes),
        "total_trainable_parameters": int(width * width + arm_shape),
        "final_cpu": None, "final_wall": None,
        "final_train_nmse": None, "final_val_nmse": None, "final_test_nmse": None,
        "final_val_retention_nmse": None, "final_test_retention_nmse": None,
        "final_val_task_pass": False, "final_val_retention_pass": False,
        "final_val_resource_pass": False, "final_val_success": False,
        "final_test_task_pass": False, "final_test_retention_pass": False,
        "final_test_resource_pass": False, "final_test_success": False,
        "initial_checkpoint": None, "final_checkpoint": None, "last_checkpoint": None,
        "clip_steps": 0, "clip_fraction": 0.0, "grad_norm_mean": 0.0, "grad_norm_max": 0.0,
        "history": [], "wall_start_unix": time.time(), "wall_end_unix": time.time(),
        "process_pid": os.getpid(),
        "environment": _base_environment(config, task["stage"], Path(task["archive"])),
        "protocol": f"ARC-AOS Phase 2 aggregation pilot v1 {task['stage']} fusion {arm}",
        "implementation_version": VERSION,
    }
    return record


def run_fusion(task: dict) -> dict:
    config = task["config"]
    stage = task["stage"]
    arm = task["arm"]
    family = task["family"]
    seed = int(task["seed"])
    width = int(task["width"])
    root_archive = Path(task["archive"])
    data_path = Path(task["data_path"])
    run_id = task["run_id"]
    base_run_id = task["base_run_id"]
    stage_archive = root_archive / stage
    checkpoints_dir = stage_archive / "fusion" / "checkpoints" / run_id
    record_path = _fusion_record_path(root_archive, stage, run_id)
    base_record_path = _base_record_path(root_archive, stage, base_run_id)
    updates = int(config["fusion_updates"])
    batch = int(config["optimizer"]["batch"])
    eval_updates = [int(v) for v in config["fusion_evaluation_updates"]]
    eval_set = set(eval_updates)
    opt_cfg = config["optimizer"]
    lr = float(opt_cfg["learning_rate"])
    beta1 = float(opt_cfg["beta1"])
    beta2 = float(opt_cfg["beta2"])
    eps = float(opt_cfg["epsilon"])
    k = width if arm == "NONE" else int(config["prototype_count"])
    base_shape = width * N_BASIS
    arm_shape = k * N_BASIS
    reduction = 1.0 - arm_shape / base_shape
    base_bytes = base_shape * 8
    arm_bytes = base_bytes if arm == "NONE" else arm_shape * 8 + width
    metadata_reduction = 0.0 if arm == "NONE" else 1.0 - arm_bytes / base_bytes

    # Dependence on a valid completed base run; preserve unavailable runs.
    if not base_record_path.exists():
        rec = _fusion_placeholder(task, "base_unavailable", "base record missing")
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_path.write_text(json.dumps(rec, indent=2, allow_nan=False) + "\n")
        return rec
    base_record = json.loads(base_record_path.read_text())
    if (base_record.get("status") != "ok"
            or int(base_record.get("updates_completed", -1)) != int(config["base_updates"])
            or not base_record.get("final_checkpoint")):
        rec = _fusion_placeholder(task, "base_unavailable", "base run not ok/complete")
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_path.write_text(json.dumps(rec, indent=2, allow_nan=False) + "\n")
        return rec

    cpu0 = time.process_time()
    wall0 = time.perf_counter()
    wall_start_unix = time.time()
    history: list[dict] = []
    status = "ok"
    failure_reason = None
    last_complete_update = 0
    last_checkpoint = None
    initial_checkpoint = None
    final_checkpoint = None
    final_train_nmse = None
    final_val_nmse = None
    final_test_nmse = None
    final_val_retention = None
    final_test_retention = None
    clip_steps = 0
    grad_norm_sum = 0.0
    grad_norm_max = 0.0
    w = None
    c_proto = None
    assign = None
    base_checkpoint_rel = None
    clusters = None
    rng = None
    opt = None
    base_pred_train = None
    base_pred_validation = None
    base_pred_test = None
    base_train_var = None

    try:
        data = np.load(data_path, allow_pickle=False)
        raw_train = data["raw_train"]
        raw_validation = data["raw_validation"]
        raw_test = data["raw_test"]
        y_train = data[f"{family}_train"]
        y_validation = data[f"{family}_validation"]
        y_test = data[f"{family}_test"]
        invvar = 1.0 / y_train.var(axis=0, ddof=0)
        x_train = embed(raw_train, width)
        x_validation = embed(raw_validation, width)
        x_test = embed(raw_test, width)

        base_checkpoint_rel = str(base_record["final_checkpoint"])
        with np.load(stage_archive / base_checkpoint_rel, allow_pickle=False) as z:
            base_w = np.array(z["w"], dtype=np.float64)
            base_c = np.array(z["c"], dtype=np.float64)
        if base_w.shape != (width, width) or base_c.shape != (width, N_BASIS):
            raise ValueError("base checkpoint shape mismatch")
        if not (np.all(np.isfinite(base_w)) and np.all(np.isfinite(base_c))):
            raise FloatingPointError("non-finite base checkpoint")

        # Old function and its training-output normalization are fixed by the
        # base model before any fusion update.
        base_pred_train = kernel_forward(x_train, base_w, base_c, HORIZON, "A2")
        base_pred_validation = kernel_forward(x_validation, base_w, base_c, HORIZON, "A2")
        base_pred_test = kernel_forward(x_test, base_w, base_c, HORIZON, "A2")
        if not (np.all(np.isfinite(base_pred_train))
                and np.all(np.isfinite(base_pred_validation))
                and np.all(np.isfinite(base_pred_test))):
            raise FloatingPointError("non-finite base old-function output")
        base_train_var = np.var(base_pred_train[:, ACTIVE_TIMES], axis=0, ddof=0)
        if not (np.all(np.isfinite(base_train_var)) and np.all(base_train_var > 0.0)):
            raise FloatingPointError("non-positive/non-finite base output variance")

        assign_init, proto_init, clusters = prototype_initialization(
            arm, base_w, base_c, x_validation, y_validation, invvar, config)
        w = base_w.copy()
        c_proto = proto_init.copy()
        assign = assign_init.copy()
        rng = np.random.default_rng(seed + int(config["rng_offsets"]["fusion_batch"]))
        opt = {
            "arrays": {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w),
                       "m_c_proto": np.zeros_like(c_proto),
                       "v_c_proto": np.zeros_like(c_proto)},
            "step": 0,
        }

        def snapshot(update: int) -> Path:
            path = checkpoints_dir / f"{update:05d}.npz"
            save_checkpoint(path, update, w,
                            {"c_proto": c_proto, "assign": assign}, opt, rng)
            return path

        def evaluate_check(update: int) -> None:
            nonlocal initial_checkpoint, final_checkpoint, last_checkpoint
            nonlocal final_train_nmse, final_val_nmse, final_test_nmse
            nonlocal final_val_retention, final_test_retention
            pred_tr = proto_forward(x_train, w, c_proto, assign, HORIZON, "A2")
            pred_va = proto_forward(x_validation, w, c_proto, assign, HORIZON, "A2")
            tr_nmse = nmse_outputs(pred_tr, y_train, invvar)
            va_nmse = nmse_outputs(pred_va, y_validation, invvar)
            va_ret = retention_nmse(pred_va, base_pred_validation, base_train_var)
            if not (np.all(np.isfinite(tr_nmse)) and np.all(np.isfinite(va_nmse))
                    and np.all(np.isfinite(va_ret))):
                raise FloatingPointError("non-finite fusion train/validation evaluation")
            ckpt = snapshot(update)
            rel_ckpt = str(ckpt.relative_to(stage_archive)).replace("\\", "/")
            cpu = time.process_time() - cpu0
            wall = time.perf_counter() - wall0
            row = {
                "run_id": run_id, "update": update, "cpu": cpu, "wall": wall,
                "train_loss": float(np.mean(tr_nmse)),
                "train_nmse": [float(v) for v in tr_nmse],
                "val_nmse": [float(v) for v in va_nmse],
                "val_mean": float(np.mean(va_nmse)),
                "val_retention_nmse": [float(v) for v in va_ret],
                "val_retention_min": float(np.min(1.0 - va_ret)),
                "checkpoint": rel_ckpt,
            }
            history.append(row)
            last_checkpoint = rel_ckpt
            if update == 0:
                initial_checkpoint = rel_ckpt
            if update == updates:
                final_checkpoint = rel_ckpt
                final_train_nmse = [float(v) for v in tr_nmse]
                final_val_nmse = [float(v) for v in va_nmse]
                final_val_retention = [float(v) for v in va_ret]
                pred_te = proto_forward(x_test, w, c_proto, assign, HORIZON, "A2")
                te_nmse = nmse_outputs(pred_te, y_test, invvar)
                te_ret = retention_nmse(pred_te, base_pred_test, base_train_var)
                if not (np.all(np.isfinite(te_nmse)) and np.all(np.isfinite(te_ret))):
                    raise FloatingPointError("non-finite fusion final test evaluation")
                final_test_nmse = [float(v) for v in te_nmse]
                final_test_retention = [float(v) for v in te_ret]

        evaluate_check(0)
        last_complete_update = 0
        for step in range(1, updates + 1):
            idx = rng.integers(0, len(x_train), batch)
            xb = x_train[idx]
            yb = y_train[idx]
            loss, gw, gp = proto_loss_grad(
                xb, yb, w, c_proto, assign, HORIZON, ACTIVE_TIMES, invvar, "A2")
            if not math.isfinite(float(loss)):
                raise FloatingPointError("non-finite fusion loss")
            w, params, norm = adam_update(
                w, {"c_proto": c_proto}, opt, gw, {"c_proto": gp},
                lr, beta1, beta2, eps)
            c_proto = params["c_proto"]
            if not (np.all(np.isfinite(w)) and np.all(np.isfinite(c_proto))):
                raise FloatingPointError("non-finite fusion parameters after update")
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
            raise RuntimeError("fusion final checkpoint was not produced")
        status = "ok"
    except Exception as error:
        status = ("numerical_failure"
                  if isinstance(error, (FloatingPointError, ValueError, OverflowError))
                  else "runner_failure")
        failure_reason = f"{type(error).__name__}: {error}"
        try:
            if (w is not None and c_proto is not None and assign is not None
                    and rng is not None and opt is not None):
                path = checkpoints_dir / "failure.npz"
                save_checkpoint(path, last_complete_update, w,
                                {"c_proto": c_proto, "assign": assign}, opt, rng)
                last_checkpoint = str(path.relative_to(stage_archive)).replace("\\", "/")
        except Exception:
            pass
    cpu_end = time.process_time() - cpu0
    wall_end = time.perf_counter() - wall0
    wall_end_unix = time.time()

    val_comp = success_components(final_val_nmse, final_val_retention, reduction, config)
    test_comp = success_components(final_test_nmse, final_test_retention, reduction, config)
    record = {
        "record_type": "fusion", "run_id": run_id, "stage": stage, "arm": arm,
        "method": "A2", "width": width, "family": family, "seed": seed,
        "base_run_id": base_run_id, "base_checkpoint": base_checkpoint_rel,
        "status": status, "failure_reason": failure_reason,
        "updates_completed": last_complete_update,
        "updates_cap": updates,
        "prototype_count": k,
        "assignment": None if assign is None else [int(v) for v in assign],
        "cluster_sizes": None if clusters is None else [int(len(c)) for c in clusters],
        "activation_shape_parameters_base": base_shape,
        "activation_shape_parameters": arm_shape,
        "activation_shape_parameter_reduction": reduction,
        "stored_activation_metadata_bytes_base": base_bytes,
        "stored_activation_metadata_bytes": arm_bytes,
        "stored_activation_metadata_reduction": metadata_reduction,
        "total_trainable_parameters": int(width * width + arm_shape),
        "final_cpu": cpu_end, "final_wall": wall_end,
        "final_train_nmse": final_train_nmse,
        "final_val_nmse": final_val_nmse,
        "final_test_nmse": final_test_nmse,
        "final_val_retention_nmse": final_val_retention,
        "final_test_retention_nmse": final_test_retention,
        "final_val_task_pass": val_comp["task_pass"],
        "final_val_retention_pass": val_comp["retention_pass"],
        "final_val_resource_pass": val_comp["resource_pass"],
        "final_val_success": val_comp["success"],
        "final_test_task_pass": test_comp["task_pass"],
        "final_test_retention_pass": test_comp["retention_pass"],
        "final_test_resource_pass": test_comp["resource_pass"],
        "final_test_success": test_comp["success"],
        "initial_checkpoint": initial_checkpoint,
        "final_checkpoint": final_checkpoint,
        "last_checkpoint": last_checkpoint,
        "clip_steps": clip_steps,
        "clip_fraction": clip_steps / max(last_complete_update, 1),
        "grad_norm_mean": grad_norm_sum / max(last_complete_update, 1),
        "grad_norm_max": grad_norm_max,
        "history": history,
        "wall_start_unix": wall_start_unix, "wall_end_unix": wall_end_unix,
        "process_pid": os.getpid(),
        "environment": _base_environment(config, stage, root_archive),
        "protocol": f"ARC-AOS Phase 2 aggregation pilot v1 {stage} fusion {arm}",
        "implementation_version": VERSION,
    }
    record_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = record_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(record_path)
    return record


def run_task(task: dict) -> dict:
    if task["record_type"] == "base":
        return run_base(task)
    if task["record_type"] == "fusion":
        return run_fusion(task)
    raise ValueError(task["record_type"])


def selected_arm_for_stage(stage: str) -> str | None:
    if stage == "explore":
        return None
    if stage == "confirm":
        selection_path = EXP_OUT / "explore_selection.json"
        if not selection_path.exists():
            raise SystemExit("explore_selection.json missing; confirmation not authorized")
        selection = json.loads(selection_path.read_text())
        if selection.get("exploratory_gate") != "PASS" or not selection.get("selected_arm"):
            raise SystemExit("exploration gate did not PASS; confirmation is not authorized")
        return selection["selected_arm"]
    if stage == "major":
        confirm_path = EXP_OUT / "confirm_analysis.json"
        if not confirm_path.exists():
            raise SystemExit("confirm_analysis.json missing; major confirmation not authorized")
        confirm = json.loads(confirm_path.read_text())
        if confirm.get("decision") != "PASS" or not confirm.get("selected_arm"):
            raise SystemExit("confirmation did not PASS; major confirmation is not authorized")
        return confirm["selected_arm"]
    raise ValueError(stage)


def stage_seeds(config: dict, stage: str) -> list[int]:
    return [int(s) for s in config["model_seeds"][stage]]


def build_tasks(config: dict, stage: str, root_archive: Path) -> tuple[list[dict], list[dict], str | None]:
    if stage not in STAGES:
        raise ValueError(stage)
    selected_arm = selected_arm_for_stage(stage)
    data_path = root_archive / "data" / f"{stage}.npz"
    seeds = stage_seeds(config, stage)
    width = int(config["width"])
    base_tasks = []
    fusion_tasks = []
    for family in config["family_list"]:
        for seed in seeds:
            base_run_id = f"base_N{width}_{family}_s{seed}"
            base_tasks.append({
                "config": config, "record_type": "base", "stage": stage,
                "family": family, "seed": seed, "width": width,
                "archive": str(root_archive), "data_path": str(data_path),
                "run_id": base_run_id,
            })
            for arm in config["arms"]:
                fusion_tasks.append({
                    "config": config, "record_type": "fusion", "stage": stage,
                    "arm": arm, "family": family, "seed": seed, "width": width,
                    "archive": str(root_archive), "data_path": str(data_path),
                    "base_run_id": base_run_id,
                    "run_id": f"fusion_{arm}_N{width}_{family}_s{seed}",
                })
    base_tasks.sort(key=lambda t: (FAMILIES.index(t["family"]), t["seed"]))
    fusion_tasks.sort(key=lambda t: (ARMS.index(t["arm"]), FAMILIES.index(t["family"]), t["seed"]))
    return base_tasks, fusion_tasks, selected_arm


def environment_record(config: dict, stage: str, workers: int, root_archive: Path) -> dict:
    import scipy
    from threadpoolctl import threadpool_info
    return {
        "study": "ARC-AOS", "phase": "phase_02_fusion_v1", "version": VERSION,
        "stage": stage, "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version, "executable": sys.executable,
        "platform": platform.platform(), "processor": platform.processor(),
        "cpu_count": os.cpu_count(), "gpu": "not used",
        "numpy": np.__version__, "scipy": scipy.__version__,
        "blas": threadpool_info(), "precision": "float64",
        "batch": int(config["optimizer"]["batch"]), "horizon": HORIZON,
        "width": int(config["width"]), "workers": workers, "threads_per_worker": 1,
        "backend": "NumPy CPU BLAS; K1 local cubic kernel; tied prototype wrapper",
        "config_sha256": sha256_file(CONFIG_PATH),
        "model_py_sha256": sha256_file(ROOT / "src" / "model.py"),
        "kernel_py_sha256": sha256_file(ROOT / "src" / "model_kernel_v1.py"),
        "prototype_py_sha256": sha256_file(ROOT / "src" / "model_prototype_v1.py"),
        "runner_sha256": sha256_file(Path(__file__)),
        "core_sha256": sha256_file(REPO / "arc" / "core.py"),
        "archive": str(root_archive), "stage_archive": str(root_archive / stage),
        "timing_note": ("Per-run process CPU from before loading that run's inputs "
                        "through completed scheduled checkpoint serialization; "
                        "test evaluation is included at the final fusion checkpoint; "
                        "concurrent wall times are not isolated benchmarks."),
    }


def write_public_tables(base_records: list[dict], fusion_records: list[dict],
                        out_dir: Path, stage: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    def flatten_list(row: dict, key: str, prefix: str | None = None) -> None:
        vals = row.pop(key)
        label = prefix or key
        if vals is None:
            for j in range(3):
                row[f"{label}_{j}"] = None
        else:
            for j in range(3):
                row[f"{label}_{j}"] = vals[j]

    base_rows, base_hist_rows = [], []
    for r in sorted(base_records, key=lambda x: (FAMILIES.index(x["family"]), x["seed"])):
        flat = {k: v for k, v in r.items() if k not in ("history", "environment")}
        for key in ("final_train_nmse", "final_val_nmse", "final_test_nmse",
                    "final_train_output_variance"):
            flatten_list(flat, key)
        flat["final_val_pass"] = int(flat["final_val_pass"])
        flat["final_test_pass"] = int(flat["final_test_pass"])
        base_rows.append(flat)
        for h in r.get("history", []):
            row = {"run_id": r["run_id"], "stage": stage, "family": r["family"],
                   "seed": r["seed"], "update": h["update"], "cpu": h["cpu"],
                   "wall": h["wall"], "train_loss": h["train_loss"],
                   "val_mean": h["val_mean"], "val_gate": int(h["val_gate"]),
                   "checkpoint": h["checkpoint"]}
            for j in range(3):
                row[f"train_nmse_{j}"] = h["train_nmse"][j]
                row[f"val_nmse_{j}"] = h["val_nmse"][j]
            base_hist_rows.append(row)

    fusion_rows, fusion_hist_rows = [], []
    for r in sorted(fusion_records, key=lambda x: (ARMS.index(x["arm"]),
                                                   FAMILIES.index(x["family"]),
                                                   x["seed"])):
        flat = {k: v for k, v in r.items() if k not in
                ("history", "environment", "assignment", "cluster_sizes")}
        for key in ("final_train_nmse", "final_val_nmse", "final_test_nmse",
                    "final_val_retention_nmse", "final_test_retention_nmse"):
            flatten_list(flat, key)
        for key in ("final_val_task_pass", "final_val_retention_pass",
                    "final_val_resource_pass", "final_val_success",
                    "final_test_task_pass", "final_test_retention_pass",
                    "final_test_resource_pass", "final_test_success"):
            flat[key] = int(flat[key])
        flat["assignment"] = ("" if r["assignment"] is None
                              else "|".join(str(v) for v in r["assignment"]))
        flat["cluster_sizes"] = ("" if r["cluster_sizes"] is None
                                 else "|".join(str(v) for v in r["cluster_sizes"]))
        fusion_rows.append(flat)
        for h in r.get("history", []):
            row = {"run_id": r["run_id"], "stage": stage, "arm": r["arm"],
                   "family": r["family"], "seed": r["seed"],
                   "update": h["update"], "cpu": h["cpu"], "wall": h["wall"],
                   "train_loss": h["train_loss"], "val_mean": h["val_mean"],
                   "val_retention_min": h["val_retention_min"],
                   "checkpoint": h["checkpoint"]}
            for j in range(3):
                row[f"train_nmse_{j}"] = h["train_nmse"][j]
                row[f"val_nmse_{j}"] = h["val_nmse"][j]
                row[f"val_retention_nmse_{j}"] = h["val_retention_nmse"][j]
            fusion_hist_rows.append(row)

    def write_csv(path: Path, rows: list[dict]) -> None:
        if not rows:
            return
        fields = []
        seen = set()
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    seen.add(key)
                    fields.append(key)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    prefix = "" if stage == "explore" else f"{stage}_"
    write_csv(out_dir / f"{prefix}base_runs.csv", base_rows)
    write_csv(out_dir / f"{prefix}base_histories.csv", base_hist_rows)
    write_csv(out_dir / f"{prefix}fusion_runs.csv", fusion_rows)
    write_csv(out_dir / f"{prefix}fusion_histories.csv", fusion_hist_rows)


def _infra_record(task: dict, error_text: str) -> dict:
    if task["record_type"] == "base":
        config = task["config"]
        return {
            "record_type": "base", "run_id": task["run_id"], "stage": task["stage"],
            "arm": None, "method": "A2", "width": int(task["width"]),
            "family": task["family"], "seed": int(task["seed"]),
            "status": "infrastructure_failure", "failure_reason": error_text,
            "traceback": error_text, "updates_completed": 0,
            "updates_cap": int(config["base_updates"]),
            "final_cpu": None, "final_wall": None,
            "final_train_nmse": None, "final_val_nmse": None, "final_test_nmse": None,
            "final_train_output_variance": None,
            "final_val_pass": False, "final_test_pass": False,
            "initial_checkpoint": None, "final_checkpoint": None, "last_checkpoint": None,
            "history": [],
            "environment": _base_environment(config, task["stage"], Path(task["archive"])),
            "protocol": f"ARC-AOS Phase 2 aggregation pilot v1 {task['stage']} base",
            "implementation_version": VERSION,
        }
    config = task["config"]
    rec = _fusion_placeholder(task, "infrastructure_failure", error_text)
    rec["traceback"] = error_text
    return rec


def run_pending(tasks: list[dict], workers: int, record_path_fn, resume: bool,
                stage_archive: Path) -> list[dict]:
    pending = []
    records = []
    for task in tasks:
        rp = record_path_fn(task)
        if resume and rp.exists():
            records.append(json.loads(rp.read_text()))
        else:
            pending.append(task)
    started = time.time()
    if pending:
        if workers == 1:
            for task in pending:
                try:
                    rec = run_task(task)
                except Exception as error:
                    rec = _infra_record(task, f"{type(error).__name__}: {error}\n{traceback.format_exc()}")
                    rp = record_path_fn(task)
                    rp.parent.mkdir(parents=True, exist_ok=True)
                    rp.write_text(json.dumps(rec, indent=2, allow_nan=False) + "\n")
                records.append(rec)
                print(json.dumps({"done": rec["run_id"], "type": rec["record_type"],
                                  "status": rec["status"],
                                  "cpu": None if rec["final_cpu"] is None else round(rec["final_cpu"], 3),
                                  "elapsed": round(time.time() - started, 1)}), flush=True)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(run_task, task): task for task in pending}
                for fut in concurrent.futures.as_completed(futures):
                    task = futures[fut]
                    try:
                        rec = fut.result()
                    except Exception as error:
                        rec = _infra_record(task, f"{type(error).__name__}: {error}\n{traceback.format_exc()}")
                        rp = record_path_fn(task)
                        rp.parent.mkdir(parents=True, exist_ok=True)
                        rp.write_text(json.dumps(rec, indent=2, allow_nan=False) + "\n")
                    records.append(rec)
                    print(json.dumps({"done": rec["run_id"], "type": rec["record_type"],
                                      "status": rec["status"],
                                      "cpu": None if rec["final_cpu"] is None else round(rec["final_cpu"], 3),
                                      "elapsed": round(time.time() - started, 1)}), flush=True)
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, default="explore")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--archive", type=Path, default=ROOT_ARCHIVE)
    parser.add_argument("--resume", action="store_true")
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
    base_tasks, fusion_tasks, selected_arm = build_tasks(config, args.stage, root_archive)
    stage_archive = root_archive / args.stage
    stage_archive.mkdir(parents=True, exist_ok=True)

    base_rec_path = lambda t: _base_record_path(root_archive, args.stage, t["run_id"])
    fusion_rec_path = lambda t: _fusion_record_path(root_archive, args.stage, t["run_id"])
    print(json.dumps({"stage": args.stage, "selected_arm": selected_arm,
                      "base_tasks": len(base_tasks), "fusion_tasks": len(fusion_tasks),
                      "workers": workers, "archive": str(stage_archive)}), flush=True)
    base_records = run_pending(base_tasks, workers, base_rec_path, args.resume, stage_archive)
    fusion_records = run_pending(fusion_tasks, workers, fusion_rec_path, args.resume, stage_archive)
    write_public_tables(base_records, fusion_records, EXP_OUT, args.stage)

    expected_base = len(base_tasks)
    expected_fusion = len(fusion_tasks)
    base_ok = (len(base_records) == expected_base
               and all(r.get("status") == "ok" for r in base_records))
    fusion_ok = (len(fusion_records) == expected_fusion
                 and all(r.get("status") == "ok" for r in fusion_records))
    print(json.dumps({
        "stage": args.stage,
        "base_records": len(base_records), "base_ok": base_ok,
        "fusion_records": len(fusion_records), "fusion_ok": fusion_ok,
        "base_statuses": {s: sum(1 for r in base_records if r["status"] == s)
                          for s in sorted({r["status"] for r in base_records})},
        "fusion_statuses": {s: sum(1 for r in fusion_records if r["status"] == s)
                            for s in sorted({r["status"] for r in fusion_records})},
    }), flush=True)
    return 0 if base_ok and fusion_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
