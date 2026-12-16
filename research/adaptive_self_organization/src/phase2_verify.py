"""Independent post-run verifier for ARC-AOS Phase 2 fusion pilot v1.

Checks frozen provenance and prior kernel-v1/v1/diagnostic state, regenerates
frozen stage datasets, verifies complete base/fusion grids, replays saved
checkpoints and recorded metrics, reconstructs arm initials (including
deterministic clustering and causal bottleneck profiles) from base final
checkpoints, recomputes resource accounting and stage gates, validates the
external archive manifest, and verifies the learning-run ledger.
"""
from __future__ import annotations

import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.model import N_BASIS, basis as dense_basis  # noqa: E402
from src.model_kernel_v1 import forward as kernel_forward  # noqa: E402

EXP_OUT = ROOT / "experiments" / "phase_02_fusion_v1"
CONFIG_PATH = ROOT / "configs" / "phase2_fusion_v1.json"
MANIFEST_PATH = EXP_OUT / "phase2_manifest.json"
DEFAULT_ARCHIVE = Path.home() / "ARC_Library" / "ARC_AOS_phase2_fusion_v1"
KERNEL_CONFIG_PATH = ROOT / "configs" / "phase1_kernel_v1.json"
V1_CONFIG_PATH = ROOT / "configs" / "phase1_v1.json"
KERNEL_MANIFEST_PATH = ROOT / "experiments" / "phase_01_kernel_v1" / "kernel_manifest.json"
KERNEL_VERIFY_PATH = ROOT / "experiments" / "phase_01_kernel_v1" / "verification.json"
V1_SELECTION_PATH = ROOT / "experiments" / "phase_01_exploration" / "selection.json"
DIAG_JSON_PATH = ROOT / "experiments" / "phase_01_diagnostic_v1" / "diagnostic.json"
PROTO_JSON_PATH = EXP_OUT / "proto_verification.json"
PROTO_FAIL_PATH = EXP_OUT / "proto_verification_v1_fail.json"
ACTIVE_TIMES = np.array([1, 3, 5], dtype=np.int64)
HORIZON = 6
FAMILIES = ("polynomial", "nonpolynomial", "recurrent", "mixed")
ARMS = ("NONE", "SHAPE", "CAUSAL", "RESOURCE", "COMBINED")
STAGES = ("explore", "confirm", "major")
REPLAY_TOL = 1e-12
TARGET_TOL = 1e-15
INIT_TOL = 1e-14


def text_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def raw_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def independent_targets(raw: np.ndarray, family: str) -> np.ndarray:
    u, v = raw[:, 0], raw[:, 1]
    old, cur = 0.5 * v, 0.5 * u
    rs = []
    for _ in range(6):
        nxt = 0.7 * cur + 0.2 * old + 0.2 * cur * old
        old, cur = cur, nxt
        rs.append(cur)
    if family == "polynomial":
        return np.column_stack([0.5 * u * u, 0.5 * u * v, 0.5 * u * u * u])
    if family == "nonpolynomial":
        return np.column_stack([0.5 * np.sin(np.pi * u), 0.5 * np.abs(v),
                                0.5 * u / (1.0 + v * v)])
    if family == "recurrent":
        return np.column_stack([rs[1], rs[3], rs[5]])
    if family == "mixed":
        return np.column_stack([0.5 * u * u, 0.5 * np.sin(np.pi * u), rs[5]])
    raise ValueError(family)


def embed(raw: np.ndarray, width: int) -> np.ndarray:
    x = np.zeros((len(raw), width), dtype=np.float64)
    x[:, 0] = 0.5 * raw[:, 0]
    x[:, 1] = 0.5 * raw[:, 1]
    return x


def initial_w(width: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(width, width)))
    signs = np.where(np.diag(r) >= 0, 1.0, -1.0)
    return q * signs


def nmse_outputs(pred, target, invvar):
    residual = pred[:, ACTIVE_TIMES] - target
    return np.mean(residual * residual, axis=0) * invvar


def retention_nmse(pred, base_pred, base_train_var):
    residual = pred[:, ACTIVE_TIMES] - base_pred[:, ACTIVE_TIMES]
    return np.mean(residual * residual, axis=0) / base_train_var


def max_abs(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return math.inf
    if a.size == 0:
        return 0.0
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return math.inf
    return float(np.max(np.abs(a - b)))


def finite_vector3(value) -> bool:
    if value is None:
        return False
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return bool(arr.shape == (3,) and np.all(np.isfinite(arr)))


def close_obj(a, b, tol=1e-12, path="root"):
    def norm_inf(x):
        if isinstance(x, str) and x in ("inf", "-inf", "nan"):
            return float(x)
        return x
    a, b = norm_inf(a), norm_inf(b)
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return False, f"{path}: keys differ {sorted(set(a) ^ set(b))[:5]}"
        for k in a:
            ok, msg = close_obj(a[k], b[k], tol, f"{path}.{k}")
            if not ok:
                return False, msg
        return True, "ok"
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False, f"{path}: len {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            ok, msg = close_obj(x, y, tol, f"{path}[{i}]")
            if not ok:
                return False, msg
        return True, "ok"
    if isinstance(a, bool) or isinstance(b, bool):
        return (a == b), "ok" if a == b else f"{path}: {a!r} != {b!r}"
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if math.isnan(fa) or math.isnan(fb) or math.isinf(fa) or math.isinf(fb):
            ok = (math.isnan(fa) and math.isnan(fb)) or (
                math.isinf(fa) and math.isinf(fb) and (fa > 0) == (fb > 0))
            return ok, "ok" if ok else f"{path}: nonfinite {a} vs {b}"
        if abs(fa - fb) <= tol * max(1.0, abs(fa), abs(fb)):
            return True, "ok"
        return False, f"{path}: {a} != {b}"
    if a is None or b is None:
        return (a is None and b is None), "ok" if (a is None and b is None) else f"{path}: {a!r} != {b!r}"
    return (a == b), "ok" if a == b else f"{path}: {a!r} != {b!r}"


def pairwise_euclidean(vectors):
    v = np.asarray(vectors, dtype=np.float64)
    diff = v[:, None, :] - v[None, :, :]
    d = np.sqrt(np.sum(diff * diff, axis=2))
    np.fill_diagonal(d, 0.0)
    return d


def normalize_distance(d):
    out = np.array(d, dtype=np.float64, copy=True)
    np.fill_diagonal(out, 0.0)
    n = out.shape[0]
    if n <= 1:
        return np.zeros_like(out)
    mask = ~np.eye(n, dtype=bool)
    m = float(np.max(out[mask]))
    if m == 0.0:
        return np.zeros_like(out)
    return out / m


def average_linkage_clusters(dist, k):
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
    return sorted((sorted(members[a]) for a in active), key=lambda m: m[0])


def reconstruct_init(arm, base_w, base_c, x_val, y_val, invvar, config,
                     shape_dist=None, causal_dist=None):
    width = base_c.shape[0]
    k = width if arm == "NONE" else int(config["prototype_count"])
    if arm == "NONE":
        clusters = [[i] for i in range(width)]
    elif arm == "RESOURCE":
        clusters = [[j, j + k] for j in range(k)]
    else:
        if arm == "SHAPE":
            dist = shape_dist
        elif arm == "CAUSAL":
            dist = causal_dist
        elif arm == "COMBINED":
            dist = 0.5 * (normalize_distance(shape_dist)
                          + normalize_distance(causal_dist))
        else:
            raise ValueError(arm)
        clusters = average_linkage_clusters(dist, k)
    assign = np.zeros(width, dtype=np.int64)
    for ci, members in enumerate(clusters):
        assign[members] = ci
    proto = np.stack([base_c[members].mean(axis=0) for members in clusters])
    return assign, proto, clusters


def shape_distance_for_base(base_c, config):
    lo, hi = [float(v) for v in config["shape_grid_range"]]
    grid = np.linspace(lo, hi, int(config["shape_grid_points"]), dtype=np.float64)
    bv, _ = dense_basis(grid)
    vecs = base_c @ bv.T
    return pairwise_euclidean(vecs)


def causal_distance_for_base(base_w, base_c, x_val, y_val, invvar):
    pred_base = kernel_forward(x_val, base_w, base_c, HORIZON, "A2")
    base_nmse = nmse_outputs(pred_base, y_val, invvar)
    profiles = np.empty((base_c.shape[0], 3), dtype=np.float64)
    c_abl = base_c.copy()
    for i in range(base_c.shape[0]):
        row = c_abl[i].copy()
        c_abl[i] = 0.0
        profiles[i] = (nmse_outputs(
            kernel_forward(x_val, base_w, c_abl, HORIZON, "A2"),
            y_val, invvar) - base_nmse)
        c_abl[i] = row
    return pairwise_euclidean(profiles)


def base_run_valid(rec, config):
    return bool(rec is not None and rec.get("record_type") == "base"
                and rec.get("status") == "ok"
                and int(rec.get("updates_completed", -1)) == int(config["base_updates"])
                and int(rec.get("updates_cap", -1)) == int(config["base_updates"]))


def activation_reduction(rec, config):
    width = int(rec.get("width", config["width"]))
    base_shape = width * 8
    arm_shape = base_shape if rec.get("arm") == "NONE" else int(config["prototype_count"]) * 8
    return 1.0 - arm_shape / base_shape


def fusion_success(rec, config, split):
    if rec is None or rec.get("record_type") != "fusion":
        return False
    if (rec.get("status") != "ok"
            or int(rec.get("updates_completed", -1)) != int(config["fusion_updates"])
            or int(rec.get("updates_cap", -1)) != int(config["fusion_updates"])):
        return False
    task = rec.get("final_val_nmse") if split == "validation" else rec.get("final_test_nmse")
    ret = (rec.get("final_val_retention_nmse") if split == "validation"
           else rec.get("final_test_retention_nmse"))
    if not (finite_vector3(task) and finite_vector3(ret)):
        return False
    red = activation_reduction(rec, config)
    if not math.isfinite(red):
        return False
    return bool(np.all(np.asarray(task, dtype=np.float64) <= float(config["task_nmse_gate"]))
                and np.all(np.asarray(ret, dtype=np.float64)
                           <= float(config["old_retention_nmse_threshold"]))
                and red >= float(config["min_activation_resource_reduction"]))


def success_flags(task, ret, reduction, config):
    finite = False
    if task is not None and ret is not None and reduction is not None:
        t = np.asarray(task, dtype=np.float64)
        r = np.asarray(ret, dtype=np.float64)
        finite = bool(t.shape == (3,) and r.shape == (3,)
                      and np.all(np.isfinite(t)) and np.all(np.isfinite(r))
                      and math.isfinite(float(reduction)))
    if not finite:
        return {"task_pass": False, "retention_pass": False,
                "resource_pass": False, "success": False}
    task_pass = bool(np.all(t <= float(config["task_nmse_gate"])))
    ret_pass = bool(np.all(r <= float(config["old_retention_nmse_threshold"])))
    res_pass = bool(float(reduction) >= float(config["min_activation_resource_reduction"]))
    return {"task_pass": task_pass, "retention_pass": ret_pass,
            "resource_pass": res_pass,
            "success": bool(task_pass and ret_pass and res_pass)}


def record_has_finite_history(rec, expected_updates, expected_len):
    hist = rec.get("history")
    if not isinstance(hist, list) or len(hist) != expected_len:
        return False
    if [int(h.get("update", -1)) for h in hist] != expected_updates:
        return False
    for h in hist:
        if not (finite_vector3(h.get("train_nmse")) and finite_vector3(h.get("val_nmse"))):
            return False
        if not (math.isfinite(float(h.get("cpu"))) and math.isfinite(float(h.get("wall")))
                and math.isfinite(float(h.get("train_loss")))
                and math.isfinite(float(h.get("val_mean")))):
            return False
    return True


def verify_base_record(stage, rec, archive, config, data, stage_archive, x_tr, x_va, x_te):
    """Return (ok, message, replayed_checkpoints)."""
    width = int(config["width"])
    updates = int(config["base_updates"])
    eval_updates = [int(v) for v in config["base_evaluation_updates"]]
    fam = rec.get("family")
    seed = int(rec.get("seed", -1))
    run_id = rec.get("run_id")
    expected_id = f"base_N{width}_{fam}_s{seed}"
    if not (rec.get("record_type") == "base" and run_id == expected_id
            and rec.get("stage") == stage and rec.get("method") == "A2"
            and rec.get("arm") is None and int(rec.get("width", -1)) == width
            and fam in FAMILIES and int(rec.get("updates_cap", -1)) == updates):
        return False, "base metadata mismatch", 0
    if rec.get("status") != "ok":
        if not isinstance(rec.get("failure_reason"), str) or not rec["failure_reason"]:
            return False, "failed base record lacks failure_reason", 0
        return True, "preserved base failure", 0
    if int(rec.get("updates_completed", -1)) != updates:
        return False, "ok base run incomplete", 0
    hist = rec.get("history")
    if not record_has_finite_history(rec, eval_updates, len(eval_updates)):
        return False, "base history structure/finiteness mismatch", 0
    if rec.get("initial_checkpoint") != hist[0]["checkpoint"]:
        return False, "base initial_checkpoint mismatch", 0
    if rec.get("final_checkpoint") != hist[-1]["checkpoint"]:
        return False, "base final_checkpoint mismatch", 0
    for i in range(len(hist)):
        if not (archive / stage / hist[i]["checkpoint"]).exists():
            return False, f"base checkpoint missing at update {hist[i]['update']}", 0
        if i and (float(hist[i]["cpu"]) < float(hist[i - 1]["cpu"]) - 1e-9
                  or float(hist[i]["wall"]) < float(hist[i - 1]["wall"]) - 1e-9):
            return False, "base timing not monotone", 0
    if float(rec.get("final_cpu", -1.0)) < float(hist[-1]["cpu"]) - 1e-9:
        return False, "base final_cpu below last history cpu", 0
    y_tr = data[f"{fam}_train"]; y_va = data[f"{fam}_validation"]; y_te = data[f"{fam}_test"]
    invvar = 1.0 / y_tr.var(axis=0, ddof=0)
    with np.load(archive / stage / hist[0]["checkpoint"], allow_pickle=False) as z0:
        w0 = np.asarray(z0["w"], dtype=np.float64)
        c0 = np.asarray(z0["c"], dtype=np.float64)
    if (max_abs(w0, initial_w(width, seed)) > INIT_TOL
            or c0.shape != (width, 8) or max_abs(c0, np.zeros((width, 8))) > INIT_TOL):
        return False, "base initial checkpoint differs from frozen initialization", 0
    for h in hist:
        with np.load(archive / stage / h["checkpoint"], allow_pickle=False) as z:
            if int(z["update"]) != int(h["update"]):
                return False, f"base checkpoint update mismatch {h['update']}", 0
            w = np.asarray(z["w"], dtype=np.float64)
            c = np.asarray(z["c"], dtype=np.float64)
        if not (np.all(np.isfinite(w)) and np.all(np.isfinite(c))):
            return False, "non-finite base checkpoint", 0
        pred_tr = kernel_forward(x_tr, w, c, HORIZON, "A2")
        pred_va = kernel_forward(x_va, w, c, HORIZON, "A2")
        tr = nmse_outputs(pred_tr, y_tr, invvar)
        va = nmse_outputs(pred_va, y_va, invvar)
        if (max_abs(tr, h["train_nmse"]) > REPLAY_TOL
                or max_abs(va, h["val_nmse"]) > REPLAY_TOL
                or abs(float(np.mean(tr)) - float(h["train_loss"])) > REPLAY_TOL
                or abs(float(np.mean(va)) - float(h["val_mean"])) > REPLAY_TOL):
            return False, f"base history metric replay mismatch {h['update']}", 0
        if bool(h["val_gate"]) != bool(np.all(va <= float(config["task_nmse_gate"]))):
            return False, "base val_gate mismatch", 0
    final_hist = hist[-1]
    with np.load(archive / stage / rec["final_checkpoint"], allow_pickle=False) as zf:
        wf = np.asarray(zf["w"], dtype=np.float64)
        cf = np.asarray(zf["c"], dtype=np.float64)
    tr_f = nmse_outputs(kernel_forward(x_tr, wf, cf, HORIZON, "A2"), y_tr, invvar)
    va_f = nmse_outputs(kernel_forward(x_va, wf, cf, HORIZON, "A2"), y_va, invvar)
    te_f = nmse_outputs(kernel_forward(x_te, wf, cf, HORIZON, "A2"), y_te, invvar)
    var_f = np.var(kernel_forward(x_tr, wf, cf, HORIZON, "A2")[:, ACTIVE_TIMES],
                   axis=0, ddof=0)
    if (max_abs(tr_f, rec["final_train_nmse"]) > REPLAY_TOL
            or max_abs(va_f, rec["final_val_nmse"]) > REPLAY_TOL
            or max_abs(te_f, rec["final_test_nmse"]) > REPLAY_TOL
            or max_abs(var_f, rec["final_train_output_variance"]) > REPLAY_TOL
            or max_abs(tr_f, final_hist["train_nmse"]) > REPLAY_TOL
            or max_abs(va_f, final_hist["val_nmse"]) > REPLAY_TOL):
        return False, "base final metric replay mismatch", 0
    if bool(rec["final_val_pass"]) != bool(np.all(va_f <= float(config["task_nmse_gate"]))):
        return False, "base final_val_pass mismatch", 0
    if bool(rec["final_test_pass"]) != bool(np.all(te_f <= float(config["task_nmse_gate"]))):
        return False, "base final_test_pass mismatch", 0
    return True, "ok", len(hist)


def verify_fusion_record(stage, rec, base_records, archive, config, data, stage_archive,
                         x_tr, x_va, x_te, init_cache, base_pred_cache):
    width = int(config["width"])
    updates = int(config["fusion_updates"])
    eval_updates = [int(v) for v in config["fusion_evaluation_updates"]]
    arm = rec.get("arm")
    fam = rec.get("family")
    seed = int(rec.get("seed", -1))
    run_id = rec.get("run_id")
    expected_id = f"fusion_{arm}_N{width}_{fam}_s{seed}"
    base_id = f"base_N{width}_{fam}_s{seed}"
    if not (rec.get("record_type") == "fusion" and run_id == expected_id
            and arm in ARMS and rec.get("stage") == stage and rec.get("method") == "A2"
            and fam in FAMILIES and int(rec.get("width", -1)) == width
            and rec.get("base_run_id") == base_id
            and int(rec.get("updates_cap", -1)) == updates):
        return False, "fusion metadata mismatch", 0, None
    base_rec = base_records.get(base_id)
    base_ok = base_run_valid(base_rec, config)
    k_expected = width if arm == "NONE" else int(config["prototype_count"])
    base_shape = width * 8
    arm_shape = k_expected * 8
    red = 1.0 - arm_shape / base_shape
    base_bytes = base_shape * 8
    arm_bytes = base_bytes if arm == "NONE" else arm_shape * 8 + width
    mred = 0.0 if arm == "NONE" else 1.0 - arm_bytes / base_bytes
    expected_resource = {
        "prototype_count": k_expected,
        "activation_shape_parameters_base": base_shape,
        "activation_shape_parameters": arm_shape,
        "activation_shape_parameter_reduction": red,
        "stored_activation_metadata_bytes_base": base_bytes,
        "stored_activation_metadata_bytes": arm_bytes,
        "stored_activation_metadata_reduction": mred,
        "total_trainable_parameters": width * width + arm_shape,
    }
    for key, val in expected_resource.items():
        got = rec.get(key)
        if got is None or abs(float(got) - float(val)) > 1e-12:
            return False, f"fusion resource mismatch {key}", 0, None
    if not base_ok:
        if rec.get("status") != "base_unavailable":
            return False, "fusion ran/succeeded despite unavailable base", 0, None
        if rec.get("assignment") is not None or rec.get("history"):
            return False, "base_unavailable placeholder carries data", 0, None
        return True, "preserved base-unavailable slot", 0, None
    if rec.get("status") != "ok":
        if not isinstance(rec.get("failure_reason"), str) or not rec["failure_reason"]:
            return False, "failed fusion record lacks failure_reason", 0, None
        return True, "preserved fusion failure", 0, None
    if int(rec.get("updates_completed", -1)) != updates:
        return False, "ok fusion run incomplete", 0, None
    hist = rec.get("history")
    if not record_has_finite_history(rec, eval_updates, len(eval_updates)):
        return False, "fusion history structure/finiteness mismatch", 0, None
    for h in hist:
        if not finite_vector3(h.get("val_retention_nmse")):
            return False, "fusion history retention non-finite", 0, None
        if not (archive / stage / h["checkpoint"]).exists():
            return False, f"fusion checkpoint missing at update {h['update']}", 0, None
    if rec.get("initial_checkpoint") != hist[0]["checkpoint"]:
        return False, "fusion initial_checkpoint mismatch", 0, None
    if rec.get("final_checkpoint") != hist[-1]["checkpoint"]:
        return False, "fusion final_checkpoint mismatch", 0, None
    for i in range(len(hist)):
        if i and (float(hist[i]["cpu"]) < float(hist[i - 1]["cpu"]) - 1e-9
                  or float(hist[i]["wall"]) < float(hist[i - 1]["wall"]) - 1e-9):
            return False, "fusion timing not monotone", 0, None
    if float(rec.get("final_cpu", -1.0)) < float(hist[-1]["cpu"]) - 1e-9:
        return False, "fusion final_cpu below last history cpu", 0, None
    if rec.get("base_checkpoint") != base_rec.get("final_checkpoint"):
        return False, "fusion base_checkpoint link mismatch", 0, None

    # Load base final old-function checkpoint and cache predictions/normalization.
    if base_id not in base_pred_cache:
        y_tr = data[f"{fam}_train"]; y_va = data[f"{fam}_validation"]; y_te = data[f"{fam}_test"]
        with np.load(archive / stage / base_rec["final_checkpoint"], allow_pickle=False) as zb:
            wb = np.asarray(zb["w"], dtype=np.float64)
            cb = np.asarray(zb["c"], dtype=np.float64)
        base_pred_train = kernel_forward(x_tr, wb, cb, HORIZON, "A2")
        base_pred_val = kernel_forward(x_va, wb, cb, HORIZON, "A2")
        base_pred_test = kernel_forward(x_te, wb, cb, HORIZON, "A2")
        var = np.var(base_pred_train[:, ACTIVE_TIMES], axis=0, ddof=0)
        if not (np.all(np.isfinite(base_pred_train))
                and np.all(np.isfinite(base_pred_val))
                and np.all(np.isfinite(base_pred_test))
                and np.all(np.isfinite(var)) and np.all(var > 0.0)):
            return False, "base old-function replay invalid", 0, None
        base_pred_cache[base_id] = (wb, cb, base_pred_train, base_pred_val,
                                    base_pred_test, var)
    wb, cb, base_pred_train, base_pred_val, base_pred_test, base_var = base_pred_cache[base_id]
    if max_abs(base_var, base_rec["final_train_output_variance"]) > REPLAY_TOL:
        return False, "base output variance cache mismatch", 0, None

    # Independent prototype initialization reproduction from base final checkpoint.
    invvar = 1.0 / data[f"{fam}_train"].var(axis=0, ddof=0)
    if (base_id, arm) not in init_cache:
        shape_dist = None
        causal_dist = None
        if arm in ("SHAPE", "COMBINED"):
            shape_dist = shape_distance_for_base(cb, config)
        if arm in ("CAUSAL", "COMBINED"):
            causal_dist = causal_distance_for_base(wb, cb, x_va, data[f"{fam}_validation"], invvar)
        assign_exp, proto_exp, clusters_exp = reconstruct_init(
            arm, wb, cb, x_va, data[f"{fam}_validation"], invvar, config,
            shape_dist=shape_dist, causal_dist=causal_dist)
        init_cache[(base_id, arm)] = (assign_exp, proto_exp, clusters_exp)
    assign_exp, proto_exp, clusters_exp = init_cache[(base_id, arm)]

    with np.load(archive / stage / hist[0]["checkpoint"], allow_pickle=False) as z0:
        w0 = np.asarray(z0["w"], dtype=np.float64)
        cp0 = np.asarray(z0["c_proto"], dtype=np.float64)
        as0 = np.asarray(z0["assign"], dtype=np.int64)
    if max_abs(w0, wb) > INIT_TOL:
        return False, "fusion initial W differs from base final W", 0, None
    if as0.shape != (width,) or not np.array_equal(as0, assign_exp):
        return False, "fusion assignment differs from independent reconstruction", 0, None
    if max_abs(cp0, proto_exp) > 1e-12:
        return False, "fusion initial prototypes differ from independent reconstruction", 0, None
    rec_assign = rec.get("assignment")
    if (not isinstance(rec_assign, list) or len(rec_assign) != width
            or not np.array_equal(np.asarray(rec_assign, dtype=np.int64), assign_exp)):
        return False, "record assignment mismatch", 0, None
    sizes_exp = [len(c) for c in clusters_exp]
    if rec.get("cluster_sizes") != sizes_exp:
        return False, "record cluster_sizes mismatch", 0, None

    y_tr = data[f"{fam}_train"]; y_va = data[f"{fam}_validation"]; y_te = data[f"{fam}_test"]
    final_metrics = None
    for h in hist:
        with np.load(archive / stage / h["checkpoint"], allow_pickle=False) as z:
            if int(z["update"]) != int(h["update"]):
                return False, f"fusion checkpoint update mismatch {h['update']}", 0, None
            w = np.asarray(z["w"], dtype=np.float64)
            cp = np.asarray(z["c_proto"], dtype=np.float64)
            ass = np.asarray(z["assign"], dtype=np.int64)
        if not (np.all(np.isfinite(w)) and np.all(np.isfinite(cp))):
            return False, "non-finite fusion checkpoint", 0, None
        if not np.array_equal(ass, assign_exp):
            return False, "fusion checkpoint assignment changed", 0, None
        if not (ass.shape == (width,) and ass.min() >= 0 and ass.max() < cp.shape[0]):
            return False, "fusion checkpoint assignment invalid", 0, None
        c_exp = cp[ass]
        pred_tr = kernel_forward(x_tr, w, c_exp, HORIZON, "A2")
        pred_va = kernel_forward(x_va, w, c_exp, HORIZON, "A2")
        tr = nmse_outputs(pred_tr, y_tr, invvar)
        va = nmse_outputs(pred_va, y_va, invvar)
        va_ret = retention_nmse(pred_va, base_pred_val, base_var)
        if (max_abs(tr, h["train_nmse"]) > REPLAY_TOL
                or max_abs(va, h["val_nmse"]) > REPLAY_TOL
                or max_abs(va_ret, h["val_retention_nmse"]) > REPLAY_TOL
                or abs(float(np.mean(tr)) - float(h["train_loss"])) > REPLAY_TOL
                or abs(float(np.mean(va)) - float(h["val_mean"])) > REPLAY_TOL):
            return False, f"fusion history metric replay mismatch {h['update']}", 0, None
        if int(h["update"]) == updates:
            pred_te = kernel_forward(x_te, w, c_exp, HORIZON, "A2")
            te = nmse_outputs(pred_te, y_te, invvar)
            te_ret = retention_nmse(pred_te, base_pred_test, base_var)
            final_metrics = (tr, va, te, va_ret, te_ret)
    tr_f, va_f, te_f, va_ret_f, te_ret_f = final_metrics
    if (max_abs(tr_f, rec["final_train_nmse"]) > REPLAY_TOL
            or max_abs(va_f, rec["final_val_nmse"]) > REPLAY_TOL
            or max_abs(te_f, rec["final_test_nmse"]) > REPLAY_TOL
            or max_abs(va_ret_f, rec["final_val_retention_nmse"]) > REPLAY_TOL
            or max_abs(te_ret_f, rec["final_test_retention_nmse"]) > REPLAY_TOL):
        return False, "fusion final metric replay mismatch", 0, None
    val_flags = success_flags(rec["final_val_nmse"], rec["final_val_retention_nmse"], red, config)
    test_flags = success_flags(rec["final_test_nmse"], rec["final_test_retention_nmse"], red, config)
    for prefix, flags in (("final_val", val_flags), ("final_test", test_flags)):
        if (bool(rec[f"{prefix}_task_pass"]) != flags["task_pass"]
                or bool(rec[f"{prefix}_retention_pass"]) != flags["retention_pass"]
                or bool(rec[f"{prefix}_resource_pass"]) != flags["resource_pass"]
                or bool(rec[f"{prefix}_success"]) != flags["success"]):
            return False, f"fusion {prefix} success flags mismatch", 0, None
    return True, "ok", len(hist), assign_exp


def verify_stage_records(stage, archive, config, datasets, checks, tokens):
    width = int(config["width"])
    seeds = [int(s) for s in config["model_seeds"][stage]]
    families = list(config["family_list"])
    data = datasets[stage]
    x_tr = embed(data["raw_train"], width)
    x_va = embed(data["raw_validation"], width)
    x_te = embed(data["raw_test"], width)
    base_dir = archive / stage / "base"
    fusion_dir = archive / stage / "fusion"
    base_expected = [f"base_N{width}_{fam}_s{seed}" for fam in families for seed in seeds]
    fusion_expected = [f"fusion_{arm}_N{width}_{fam}_s{seed}"
                       for arm in config["arms"] for fam in families for seed in seeds]
    base_errors = []
    fusion_errors = []
    base_records = {}
    fusion_records = {}
    base_ok_count = 0
    fusion_ok_count = 0
    base_checkpoints = 0
    fusion_checkpoints = 0

    base_disk = {p.stem for p in (base_dir / "records").glob("*.json")} if (base_dir / "records").exists() else set()
    if base_disk != set(base_expected):
        base_errors.append(f"base record set difference disk={len(base_disk)} expected={len(base_expected)}")
    for run_id in base_expected:
        path = base_dir / "records" / f"{run_id}.json"
        if not path.exists():
            base_errors.append(f"missing base record {run_id}")
            continue
        rec = json.loads(path.read_text())
        base_records[run_id] = rec
        ok, msg, cp = verify_base_record(stage, rec, archive, config, data,
                                         archive / stage, x_tr, x_va, x_te)
        base_checkpoints += cp
        if rec.get("status") == "ok":
            base_ok_count += 1
        if not ok:
            base_errors.append(f"{run_id}: {msg}")
    checks.append({
        "name": f"{stage}_base_complete_grid_and_records",
        "pass": bool(not base_errors and len(base_records) == len(base_expected)),
        "detail": (f"records={len(base_records)}/{len(base_expected)} ok={base_ok_count} "
                   f"replayed_checkpoints={base_checkpoints} errors={base_errors[:3]}"),
    })

    init_cache = {}
    base_pred_cache = {}
    fusion_disk = {p.stem for p in (fusion_dir / "records").glob("*.json")} if (fusion_dir / "records").exists() else set()
    if fusion_disk != set(fusion_expected):
        fusion_errors.append(f"fusion record set difference disk={len(fusion_disk)} expected={len(fusion_expected)}")
    for run_id in fusion_expected:
        path = fusion_dir / "records" / f"{run_id}.json"
        if not path.exists():
            fusion_errors.append(f"missing fusion record {run_id}")
            continue
        rec = json.loads(path.read_text())
        fusion_records[run_id] = rec
        ok, msg, cp, _ = verify_fusion_record(
            stage, rec, base_records, archive, config, data, archive / stage,
            x_tr, x_va, x_te, init_cache, base_pred_cache)
        fusion_checkpoints += cp
        if rec.get("status") == "ok":
            fusion_ok_count += 1
        if not ok:
            fusion_errors.append(f"{run_id}: {msg}")
    checks.append({
        "name": f"{stage}_fusion_complete_grid_and_records",
        "pass": bool(not fusion_errors and len(fusion_records) == len(fusion_expected)),
        "detail": (f"records={len(fusion_records)}/{len(fusion_expected)} ok={fusion_ok_count} "
                   f"replayed_checkpoints={fusion_checkpoints} errors={fusion_errors[:3]}"),
    })
    tokens["checkpoint_counts"] = tokens.get("checkpoint_counts", {})
    tokens["checkpoint_counts"][stage] = base_checkpoints + fusion_checkpoints
    return base_records, fusion_records


def arm_successes(base_by_id, fusion_by_id, config, stage, split):
    seeds = [int(s) for s in config["model_seeds"][stage]]
    families = list(config["family_list"])
    width = int(config["width"])
    out = {}
    for arm in config["arms"]:
        val_by_fam, test_by_fam = {}, {}
        runs = []
        missing = []
        base_invalid = []
        for fam in families:
            vc = tc = 0
            for seed in seeds:
                bid = f"base_N{width}_{fam}_s{seed}"
                fid = f"fusion_{arm}_N{width}_{fam}_s{seed}"
                brec = base_by_id.get(bid)
                frec = fusion_by_id.get(fid)
                if not base_run_valid(brec, config):
                    base_invalid.append(f"{fam}/s{seed}")
                if frec is None:
                    missing.append(f"{fam}/s{seed}")
                else:
                    runs.append(frec)
                if base_run_valid(brec, config) and fusion_success(frec, config, "validation"):
                    vc += 1
                if base_run_valid(brec, config) and fusion_success(frec, config, "test"):
                    tc += 1
            val_by_fam[fam] = vc
            test_by_fam[fam] = tc
        out[arm] = {
            "runs": len(runs), "expected_runs": len(families) * len(seeds),
            "missing_pairs": missing, "base_invalid_pairs": base_invalid,
            "validation_successes": sum(val_by_fam.values()),
            "test_successes": sum(test_by_fam.values()),
            "validation_successes_by_family": val_by_fam,
            "test_successes_by_family": test_by_fam,
            "runs_list": runs,
        }
    return out


def worst_metric(runs, field):
    values = []
    for r in runs:
        val = r.get(field)
        if not finite_vector3(val):
            return None
        values.extend(float(v) for v in val)
    return float(max(values)) if values else None


def compute_explore(base_by_id, fusion_by_id, config):
    sums = arm_successes(base_by_id, fusion_by_id, config, "explore", "validation")
    width = int(config["width"])
    seeds = [int(s) for s in config["model_seeds"]["explore"]]
    families = list(config["family_list"])
    candidates = {}
    for arm in config["arms"]:
        s = sums[arm]
        expected = len(families) * len(seeds)
        runs = s["runs_list"]
        cond = {
            "all_expected_runs_present": bool(s["runs"] == expected and not s["missing_pairs"]),
            "all_base_runs_ok_and_complete": bool(not s["base_invalid_pairs"]),
            "all_validation_runs_succeed": bool(s["validation_successes"] == expected),
        }
        eligible = bool(all(cond.values()))
        wret = worst_metric(runs, "final_val_retention_nmse")
        wtask = worst_metric(runs, "final_val_task_nmse")
        candidates[arm] = {
            "arm": arm, "eligible": eligible, "conditions": cond,
            "validation_successes": s["validation_successes"],
            "validation_successes_by_family": s["validation_successes_by_family"],
            "test_successes": s["test_successes"],
            "test_successes_by_family": s["test_successes_by_family"],
            "worst_validation_retention_nmse": wret,
            "worst_validation_task_nmse": wtask,
            "ranking_key": {
                "worst_validation_retention_nmse": wret,
                "worst_validation_task_nmse": wtask,
                "arm_order": ARMS.index(arm),
            },
            "rank": None,
        }
    eligible = [candidates[a] for a in config["arms"] if candidates[a]["eligible"]]
    ranked = sorted(eligible, key=lambda c: (
        c["ranking_key"]["worst_validation_retention_nmse"],
        c["ranking_key"]["worst_validation_task_nmse"],
        c["ranking_key"]["arm_order"]))
    for i, c in enumerate(ranked, 1):
        c["rank"] = i
    selected = ranked[0]["arm"] if ranked else None
    return {
        "exploratory_gate": "PASS" if selected is not None else "FAIL",
        "selected_arm": selected,
        "candidates": candidates,
        "arm_successes": {a: {k: v for k, v in sums[a].items() if k != "runs_list"}
                          for a in config["arms"]},
    }


def compute_stage(base_by_id, fusion_by_id, config, stage, selected_arm):
    sums = arm_successes(base_by_id, fusion_by_id, config, stage, "test")
    seeds = [int(s) for s in config["model_seeds"][stage]]
    families = list(config["family_list"])
    width = int(config["width"])
    config_prefix = "confirmation" if stage == "confirm" else "major"
    min_per = int(config[f"{config_prefix}_min_successes_per_family"])
    min_total = int(config[f"{config_prefix}_min_total_successes"])
    expected_base = {f"base_N{width}_{fam}_s{seed}" for fam in families for seed in seeds}
    expected_fusion = {f"fusion_{arm}_N{width}_{fam}_s{seed}"
                       for arm in config["arms"] for fam in families for seed in seeds}
    grid_complete = bool(set(base_by_id) == expected_base
                         and set(fusion_by_id) == expected_fusion)
    selected = sums[selected_arm]
    by_fam = selected["test_successes_by_family"]
    total = selected["test_successes"]
    conditions = {f"{fam}_test_successes_ge_{min_per}": bool(by_fam[fam] >= min_per)
                  for fam in families}
    conditions[f"total_test_successes_ge_{min_total}"] = bool(total >= min_total)
    conditions["complete_expected_grid"] = grid_complete
    passed = bool(all(conditions.values()))
    arm_summary = {
        a: {
            "status_ok": sum(1 for r in sums[a]["runs_list"] if r.get("status") == "ok"),
            "validation_successes": sums[a]["validation_successes"],
            "validation_successes_by_family": sums[a]["validation_successes_by_family"],
            "test_successes": sums[a]["test_successes"],
            "test_successes_by_family": sums[a]["test_successes_by_family"],
        } for a in config["arms"]
    }
    return {
        "selected_arm": selected_arm, "decision": "PASS" if passed else "FAIL",
        "conditions": conditions, "grid_complete": grid_complete,
        "selected_arm_test_successes_by_family": by_fam,
        "selected_arm_test_successes_total": total,
        "arm_summary": arm_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--out", type=Path, default=EXP_OUT)
    args = parser.parse_args()
    archive = args.archive.resolve()
    out = args.out.resolve()
    config = json.loads(CONFIG_PATH.read_text())
    kconfig = json.loads(KERNEL_CONFIG_PATH.read_text())
    v1config = json.loads(V1_CONFIG_PATH.read_text())
    checks = []
    tokens = {"checkpoint_counts": {}}

    def add(name, ok, detail=""):
        checks.append({"name": name, "pass": bool(ok), "detail": str(detail)})

    # 1) Frozen manifest and text hashes.
    manifest = json.loads(MANIFEST_PATH.read_text())
    add("manifest_version", manifest.get("version") == config["version"], manifest.get("version"))
    text_ok = True
    bad = []
    for rel, expected in manifest.get("text_files", {}).items():
        p = REPO / rel
        if not p.exists() or text_hash(p) != expected:
            text_ok = False
            bad.append(rel)
    add("manifest_text_hashes", text_ok, f"{len(manifest.get('text_files', {}))} files; bad={bad[:3]}")

    # 2) Prior kernel-v1 / v1 / diagnostic state preserved.
    kver = json.loads(KERNEL_VERIFY_PATH.read_text())
    v1sel = json.loads(V1_SELECTION_PATH.read_text())
    diag = json.loads(DIAG_JSON_PATH.read_text())
    km = json.loads(KERNEL_MANIFEST_PATH.read_text())
    prior_hash_ok = True
    prior_bad = []
    for rel, expected in km.get("text_files", {}).items():
        p = REPO / rel
        if not p.exists() or text_hash(p) != expected:
            prior_hash_ok = False
            prior_bad.append(rel)
    prior_ok = (kver.get("pass") is True
                and kver.get("major_decision") == "PASS"
                and int(kver.get("cumulative_learning_attempts", -1)) == 500
                and v1sel.get("exploratory_gate") == "FAIL"
                and v1sel.get("selected_cell") is None
                and diag.get("diagnostic_verdict") == "FUNCTION_EVALUATION_DOMINATED"
                and int(diag.get("new_learning_attempts", -1)) == 0)
    add("prior_kernel_v1_v1_diagnostic_preserved", bool(prior_ok and prior_hash_ok),
        f"kernel-v1 PASS, v1 FAIL, diagnostic verdict; prior mismatches={prior_bad[:3]}")

    # 3) Proto verification pre-run evidence.
    pver = json.loads(PROTO_JSON_PATH.read_text())
    pfail = json.loads(PROTO_FAIL_PATH.read_text())
    proto_ok = (pver.get("pass") is True
                and pver.get("checks_passed") == pver.get("checks_total") == 5
                and int(pver.get("new_learning_updates", -1)) == 0
                and pfail.get("pass") is False
                and pfail.get("checks_passed") == 4
                and pfail.get("checks_total") == 5)
    add("proto_verification_pass_and_v1_fail_preserved", proto_ok,
        f"current {pver.get('checks_passed')}/{pver.get('checks_total')}, "
        f"preserved fail {pfail.get('checks_passed')}/{pfail.get('checks_total')}")

    # 4) Frozen datasets regenerated and fresh seeds.
    datasets = {}
    ds_ok = True
    ds_detail = []
    for stage in STAGES:
        path = archive / "data" / f"{stage}.npz"
        ds = manifest.get("datasets", {}).get(stage)
        if not path.exists() or ds is None:
            ds_ok = False
            ds_detail.append(f"{stage}:missing")
            continue
        if raw_hash(path) != ds["sha256_raw"] or int(config["data_seeds"][stage]) != int(ds["data_seed"]):
            ds_ok = False
            ds_detail.append(f"{stage}:hash/seed")
            continue
        with np.load(path, allow_pickle=False) as d:
            data = {k: d[k] for k in d.files}
        datasets[stage] = data
        seed = int(config["data_seeds"][stage])
        rng = np.random.default_rng(seed)
        raw = rng.uniform(-1.0, 1.0, (4608, 2))
        raw_ok = (int(data["seed"]) == seed
                  and np.array_equal(data["raw_train"], raw[:2048])
                  and np.array_equal(data["raw_validation"], raw[2048:2560])
                  and np.array_equal(data["raw_test"], raw[2560:]))
        if not raw_ok:
            ds_ok = False
            ds_detail.append(f"{stage}:raw")
            continue
        tmax = 0.0
        for fam in FAMILIES:
            for split, raw_split in (("train", raw[:2048]), ("validation", raw[2048:2560]),
                                     ("test", raw[2560:])):
                tmax = max(tmax, float(np.max(np.abs(
                    independent_targets(raw_split, fam) - data[f"{fam}_{split}"]))))
        if tmax > TARGET_TOL:
            ds_ok = False
            ds_detail.append(f"{stage}:targets {tmax}")
    add("frozen_datasets_regenerated", ds_ok, f"max target tol {TARGET_TOL}; {ds_detail}")
    old_data_seeds = set(kconfig["data_seeds"].values()) | set(v1config["data_seeds"].values())
    old_model_seeds = (set(kconfig["model_seeds"]["explore"]) | set(kconfig["model_seeds"]["confirm"])
                       | set(kconfig["model_seeds"]["major"])
                       | set(v1config["model_seeds"]["explore"]) | set(v1config["model_seeds"]["confirm"])
                       | set(v1config["model_seeds"]["major"]))
    new_model = set(config["model_seeds"]["explore"]) | set(config["model_seeds"]["confirm"]) | set(config["model_seeds"]["major"])
    fresh_ok = (set(config["data_seeds"].values()).isdisjoint(old_data_seeds)
                and new_model.isdisjoint(old_model_seeds)
                and len(new_model) == 31
                and len(set(config["model_seeds"]["explore"])) == 3
                and len(set(config["model_seeds"]["confirm"])) == 8
                and len(set(config["model_seeds"]["major"])) == 20)
    add("fresh_seeds_disjoint_from_v1_and_kernel_v1", fresh_ok,
        "new data/model seeds; 3+8+20 unique model seeds")

    # 5) Stage records / replays.
    explore_base, explore_fusion = verify_stage_records(
        "explore", archive, config, datasets, checks, tokens)
    explore_complete = tokens["checkpoint_counts"].get("explore", 0) > 0
    explore_ok = (not any(not c["pass"] and c["name"].startswith("explore_")
                          for c in checks)
                  and explore_complete)
    if explore_ok:
        comp = compute_explore(explore_base, explore_fusion, config)
        pub_sel = json.loads((out / "explore_selection.json").read_text())
        pub_ana = json.loads((out / "explore_analysis.json").read_text())
        ok = (comp["exploratory_gate"] == pub_sel["exploratory_gate"] == pub_ana["exploratory_gate"]
              and comp["selected_arm"] == pub_sel["selected_arm"] == pub_ana["selected_arm"])
        detail = ""
        if ok:
            pub_cands = {c["arm"]: c for c in pub_sel["candidates"]}
            if set(pub_cands) != set(comp["candidates"]):
                ok = False
                detail = "candidate arm sets differ"
            else:
                for arm, c in comp["candidates"].items():
                    p = pub_cands[arm]
                    payload_c = {k: c[k] for k in (
                        "arm", "eligible", "conditions", "validation_successes",
                        "validation_successes_by_family", "worst_validation_retention_nmse",
                        "worst_validation_task_nmse", "ranking_key", "rank")}
                    payload_p = {k: p.get(k) for k in payload_c}
                    ok, detail = close_obj(payload_c, payload_p, 1e-12, f"explore_candidate_{arm}")
                    if not ok:
                        detail = f"{arm}: {detail}"
                        break
                if ok:
                    for arm in config["arms"]:
                        p = pub_ana["arm_summary"][arm]
                        c = comp["arm_successes"][arm]
                        ok, detail = close_obj(
                            {"validation_successes": c["validation_successes"],
                             "validation_successes_by_family": c["validation_successes_by_family"],
                             "test_successes": c["test_successes"],
                             "test_successes_by_family": c["test_successes_by_family"]},
                            {"validation_successes": p["validation_successes"],
                             "validation_successes_by_family": p["validation_successes_by_family"],
                             "test_successes": p["test_successes"],
                             "test_successes_by_family": p["test_successes_by_family"]},
                            1e-12, f"explore_summary_{arm}")
                        if not ok:
                            break
        add("explore_selection_independent_recompute", ok,
            f"gate={comp['exploratory_gate']} selected={comp['selected_arm']} {detail}")
        tokens["explore_computed"] = comp
    else:
        add("explore_selection_independent_recompute", False, "explore records/replays incomplete")

    # 6) Conditional confirmation/major stages.
    gate = tokens.get("explore_computed", {}).get("exploratory_gate")
    confirm_dir = archive / "confirm"
    major_dir = archive / "major"

    def stage_record_files(stage_name):
        bdir = archive / stage_name / "base" / "records"
        fdir = archive / stage_name / "fusion" / "records"
        return (sorted(bdir.glob("*.json")) if bdir.exists() else [],
                sorted(fdir.glob("*.json")) if fdir.exists() else [])

    confirm_files = stage_record_files("confirm")
    major_files = stage_record_files("major")
    confirm_present = bool(confirm_files[0] or confirm_files[1])
    major_present = bool(major_files[0] or major_files[1])
    if gate != "PASS":
        add("confirmation_not_run_after_explore_fail",
            not confirm_present and not major_present,
            f"explore gate {gate}; confirm_files={len(confirm_files[0]) + len(confirm_files[1])}, "
            f"major_files={len(major_files[0]) + len(major_files[1])}")
    else:
        selected_arm = tokens["explore_computed"]["selected_arm"]
        if not confirm_present:
            add("confirm_absent_allowed_before_launch", True,
                "exploration PASS; confirm not present")
        else:
            c_base, c_fusion = verify_stage_records(
                "confirm", archive, config, datasets, checks, tokens)
            confirm_ok = all(c["pass"] for c in checks if c["name"].startswith("confirm_"))
            if confirm_ok:
                compc = compute_stage(c_base, c_fusion, config, "confirm", selected_arm)
                pubc = json.loads((out / "confirm_analysis.json").read_text())
                ok = (compc["decision"] == pubc["decision"]
                      and compc["selected_arm"] == pubc["selected_arm"]
                      and compc["grid_complete"] == pubc["grid_complete"])
                detail = ""
                if ok:
                    ok, detail = close_obj(
                        {"conditions": compc["conditions"],
                         "selected_arm_test_successes_by_family": compc["selected_arm_test_successes_by_family"],
                         "selected_arm_test_successes_total": compc["selected_arm_test_successes_total"],
                         "arm_summary": compc["arm_summary"]},
                        {"conditions": pubc["conditions"],
                         "selected_arm_test_successes_by_family": pubc["selected_arm_test_successes_by_family"],
                         "selected_arm_test_successes_total": pubc["selected_arm_test_successes_total"],
                         "arm_summary": {a: {k: pubc["arm_summary"][a][k] for k in
                                             ("status_ok", "validation_successes",
                                              "validation_successes_by_family",
                                              "test_successes", "test_successes_by_family")}
                                         for a in config["arms"]}},
                        1e-12, "confirm")
                add("confirm_decision_independent_recompute", ok,
                    f"decision={compc['decision']} {detail}")
                tokens["confirm_decision"] = compc["decision"]
                if compc["decision"] != "PASS":
                    add("major_not_run_after_confirm_fail", not major_present,
                        f"confirm decision {compc['decision']}; major_files="
                        f"{len(major_files[0]) + len(major_files[1])}")
                elif not major_present:
                    add("major_absent_allowed_before_launch", True,
                        "confirm PASS; major not present")
                else:
                    m_base, m_fusion = verify_stage_records(
                        "major", archive, config, datasets, checks, tokens)
                    major_ok = all(c["pass"] for c in checks if c["name"].startswith("major_"))
                    if major_ok:
                        compm = compute_stage(m_base, m_fusion, config, "major", selected_arm)
                        pubm = json.loads((out / "major_analysis.json").read_text())
                        okm = (compm["decision"] == pubm["decision"]
                               and compm["selected_arm"] == pubm["selected_arm"]
                               and compm["grid_complete"] == pubm["grid_complete"])
                        detailm = ""
                        if okm:
                            okm, detailm = close_obj(
                                {"conditions": compm["conditions"],
                                 "selected_arm_test_successes_by_family": compm["selected_arm_test_successes_by_family"],
                                 "selected_arm_test_successes_total": compm["selected_arm_test_successes_total"],
                                 "arm_summary": compm["arm_summary"]},
                                {"conditions": pubm["conditions"],
                                 "selected_arm_test_successes_by_family": pubm["selected_arm_test_successes_by_family"],
                                 "selected_arm_test_successes_total": pubm["selected_arm_test_successes_total"],
                                 "arm_summary": {a: {k: pubm["arm_summary"][a][k] for k in
                                                     ("status_ok", "validation_successes",
                                                      "validation_successes_by_family",
                                                      "test_successes", "test_successes_by_family")}
                                                 for a in config["arms"]}},
                                1e-12, "major")
                        add("major_decision_independent_recompute", okm,
                            f"decision={compm['decision']} {detailm}")
                        tokens["major_decision"] = compm["decision"]

    # 7) Archive manifest integrity.
    am_path = out / "archive_manifest.csv"
    am_ok = am_path.exists()
    am_detail = ""
    am_rows = 0
    if am_ok:
        with am_path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        am_rows = len(rows)
        listed = set()
        for row in rows:
            rel = row["relative_path"]
            listed.add(rel)
            p = archive / rel
            if not p.exists() or p.stat().st_size != int(row["bytes"]) or raw_hash(p) != row["sha256"]:
                am_ok = False
                am_detail = f"mismatch {rel}"
                break
        if am_ok:
            disk = {str(p.relative_to(archive)).replace("\\", "/")
                    for p in archive.rglob("*") if p.is_file()}
            if disk != listed:
                am_ok = False
                am_detail = f"set mismatch disk={len(disk)} listed={len(listed)}"
    else:
        am_detail = "archive_manifest.csv missing"
    add("new_archive_manifest_integrity", am_ok, f"{am_rows} files; {am_detail}")

    # 8) Learning ledger (prior 500; cap 2000).
    def count_stage_records(stage_name, base=True, fusion=True):
        bdir = archive / stage_name / "base" / "records"
        fdir = archive / stage_name / "fusion" / "records"
        nb = len(list(bdir.glob("*.json"))) if base and bdir.exists() else 0
        nf = len(list(fdir.glob("*.json"))) if fusion and fdir.exists() else 0
        return nb, nf

    total_base_files = total_fusion_files = 0
    for st in STAGES:
        nb, nf = count_stage_records(st)
        total_base_files += nb
        total_fusion_files += nf
    # base_unavailable slots are preserved placeholders, not learning attempts.
    actual_fusion_attempts = 0
    for st in STAGES:
        fdir = archive / st / "fusion" / "records"
        if fdir.exists():
            for p in fdir.glob("*.json"):
                r = json.loads(p.read_text())
                if r.get("status") != "base_unavailable":
                    actual_fusion_attempts += 1
    new_attempts = total_base_files + actual_fusion_attempts
    prior = int(config["prior_learning_runs"])
    total = prior + new_attempts
    all_slots = total_base_files + total_fusion_files
    ledger_ok = (new_attempts <= int(config["maximum_new_learning_runs"])
                 and all_slots <= int(config["maximum_new_learning_runs"])
                 and total <= int(config["global_learning_run_cap"]))
    add("learning_ledger_within_cap", ledger_ok,
        f"prior {prior} + new {new_attempts} (slots {all_slots}) = {total}/"
        f"{config['global_learning_run_cap']}; max_new={config['maximum_new_learning_runs']}")

    passed = all(c["pass"] for c in checks)
    result = {
        "study": "ARC-AOS", "version": config["version"], "pass": passed,
        "checks_passed": sum(1 for c in checks if c["pass"]),
        "checks_total": len(checks), "checks": checks,
        "explore_gate": tokens.get("explore_computed", {}).get("exploratory_gate"),
        "selected_arm": tokens.get("explore_computed", {}).get("selected_arm"),
        "confirm_decision": tokens.get("confirm_decision"),
        "major_decision": tokens.get("major_decision"),
        "checkpoint_replays_by_stage": tokens.get("checkpoint_counts", {}),
        "new_learning_attempts": new_attempts,
        "cumulative_learning_attempts": total,
        "learning_run_cap": int(config["global_learning_run_cap"]),
        "maximum_new_learning_runs": int(config["maximum_new_learning_runs"]),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    with (out / "verification.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "pass", "detail"])
        writer.writeheader()
        for c in checks:
            writer.writerow(c)
    print(json.dumps({
        "pass": passed, "checks_passed": result["checks_passed"],
        "checks_total": result["checks_total"],
        "explore_gate": result["explore_gate"],
        "selected_arm": result["selected_arm"],
        "confirm_decision": result["confirm_decision"],
        "major_decision": result["major_decision"],
        "new_learning_attempts": result["new_learning_attempts"],
        "cumulative_learning_attempts": result["cumulative_learning_attempts"],
    }, indent=2))
    for c in checks:
        if not c["pass"]:
            print("FAIL", c["name"], c["detail"])
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
