"""Pre-run zero-new-learning equivalence validation for kernel K1.

Compares src/model_kernel_v1.py against the frozen dense-basis src/model.py
(and original arc/core.py for A0/A4) using existing Phase 1 v1 archive
checkpoints.  No task-learning run or parameter update is performed.  The
predeclared tolerance in configs/phase1_kernel_v1.json is 1e-12.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from arc.core import loss_grad as original_loss_grad  # noqa: E402
from arc.core import rollout as original_rollout  # noqa: E402
from src.model import basis as dense_basis  # noqa: E402
from src.model import forward as dense_forward  # noqa: E402
from src.model import loss_grad as dense_loss_grad  # noqa: E402
from src.model_kernel_v1 import (  # noqa: E402
    _index_base,
    _interval_data,
    _poly_coeffs,
    forward as kernel_forward,
    loss_grad as kernel_loss_grad,
)
from src.phase1_runner import ACTIVE_TIMES, embed, family_targets  # noqa: E402

EXP_OUT = ROOT / "experiments" / "phase_01_kernel_v1"
CONFIG_PATH = ROOT / "configs" / "phase1_kernel_v1.json"
V1_ARCHIVE = Path.home() / "ARC_Library" / "ARC_AOS_phase1_v1"
V1_MANIFEST = ROOT / "experiments" / "phase_01_exploration" / "phase1_manifest.json"


def sha256_file(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def maxdiff(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def main() -> int:
    config = json.loads(CONFIG_PATH.read_text())
    tol = float(config["kernel"]["equivalence_tolerance"])
    with np.load(V1_ARCHIVE / "data" / "explore.npz", allow_pickle=False) as d:
        raw_train = d["raw_train"]
        raw_validation = d["raw_validation"]
    rng = np.random.default_rng(2026122100)
    times = ACTIVE_TIMES
    report = {
        "version": config["version"],
        "tolerance": tol,
        "new_learning_attempts": 0,
        "input_archive": str(V1_ARCHIVE),
        "v1_archive_manifest_sha256": sha256_file(
            ROOT / "experiments" / "phase_01_exploration" / "archive_manifest.csv"),
        "scalar_local_basis": {},
        "adaptive_final_checkpoints_32_rows": {
            "count": 0, "max_forward": 0.0, "max_loss": 0.0,
            "max_grad_w": 0.0, "max_grad_c": 0.0, "max_grad_c_A3_check": 0.0,
            "worst_run": None,
            "run_ids": [],
        },
        "adaptive_full_validation_forward_subset": {
            "count": 0, "max_forward": 0.0, "cases": [],
        },
        "baseline_checkpoints_original_core": {
            "count": 0, "max_forward": 0.0, "max_loss": 0.0, "max_grad_w": 0.0,
        },
    }
    fail = False

    # 1) Local cubic correction compared to dense basis on broad z grid incl.
    #    interval boundaries, support edges and far tails.
    zs = np.concatenate([
        rng.uniform(-6.0, 6.0, 400),
        np.array([-1e3, -3.0, -2.999999, -2.5, -1.5, -0.5, 0.0, 0.5,
                  1.5, 2.5, 2.999999, 3.0, 1e3]),
    ])
    for width in (14, 28, 56):
        z2 = np.tile(zs[:, None], (1, width))
        for kind, rows in (("A1", 1), ("A2", width)):
            c = rng.normal(0.0, 0.2, (rows, 8))
            c0f, c1f, c2f, c3f = _poly_coeffs(c)
            base = _index_base(width, rows)
            poly, dpoly, _, _ = _interval_data(z2, base, c0f, c1f, c2f, c3f, True)
            vals, ders = dense_basis(z2)
            if rows == 1:
                oldv = np.sum(vals * c[0][None, None, :], axis=-1)
                oldd = np.sum(ders * c[0][None, None, :], axis=-1)
            else:
                oldv = np.sum(vals * c[None, :, :], axis=-1)
                oldd = np.sum(ders * c[None, :, :], axis=-1)
            dv = maxdiff(poly, oldv)
            dd = maxdiff(dpoly, oldd)
            report["scalar_local_basis"][f"{kind}_N{width}"] = {
                "max_value_diff": dv, "max_derivative_diff": dd}
            fail = fail or dv > tol or dd > tol

    # 2) All 108 adaptive final checkpoints from frozen Phase 1 v1 archive.
    by_method_family_seed = []
    for width in (14, 28, 56):
        for family in ("polynomial", "nonpolynomial", "recurrent", "mixed"):
            for seed in (2026121801, 2026121802, 2026121803):
                for method in ("A1", "A2", "A3"):
                    by_method_family_seed.append((method, width, family, seed))
    acc = report["adaptive_final_checkpoints_32_rows"]
    for method, width, family, seed in by_method_family_seed:
        run_id = f"{method}_N{width}_{family}_s{seed}"
        path = V1_ARCHIVE / "checkpoints" / run_id / "06000.npz"
        with np.load(path, allow_pickle=False) as z:
            w, c = z["w"], z["c"]
        x32 = embed(raw_validation[:32], width)
        y32 = family_targets(raw_validation[:32], family)
        invvar = 1.0 / family_targets(raw_train, family).var(axis=0, ddof=0)
        df = maxdiff(kernel_forward(x32, w, c, 6, method),
                     dense_forward(x32, w, c, 6, method))
        old_loss, old_gw, old_gc = dense_loss_grad(
            x32, y32, w, c, 6, times, invvar, method, compute_grad_c=(method != "A3"))
        new_loss, new_gw, new_gc = kernel_loss_grad(
            x32, y32, w, c, 6, times, invvar, method, compute_grad_c=(method != "A3"))
        dl = abs(new_loss - old_loss)
        dgw = maxdiff(new_gw, old_gw)
        dgc = maxdiff(new_gc, old_gc) if method != "A3" else 0.0
        acc["max_forward"] = max(acc["max_forward"], df)
        acc["max_loss"] = max(acc["max_loss"], dl)
        acc["max_grad_w"] = max(acc["max_grad_w"], dgw)
        acc["max_grad_c"] = max(acc["max_grad_c"], dgc)
        if method == "A3":
            # Also verify the mathematical A3 coefficient gradient when requested.
            _, _, old_gc_a3 = dense_loss_grad(
                x32, y32, w, c, 6, times, invvar, method, compute_grad_c=True)
            _, _, new_gc_a3 = kernel_loss_grad(
                x32, y32, w, c, 6, times, invvar, method, compute_grad_c=True)
            dgc_a3 = maxdiff(new_gc_a3, old_gc_a3)
            acc["max_grad_c_A3_check"] = max(acc["max_grad_c_A3_check"], dgc_a3)
            fail = fail or dgc_a3 > tol
        acc["count"] += 1
        acc["run_ids"].append(run_id)
        worst = max(df, dl, dgw, dgc)
        if acc["worst_run"] is None or worst > acc["worst_run"]["max_diff"]:
            acc["worst_run"] = {"run_id": run_id, "max_diff": worst,
                                "forward": df, "loss": dl, "grad_w": dgw, "grad_c": dgc}
        fail = fail or max(df, dl, dgw, dgc) > tol

    # 3) Full 512-row validation forward on a fixed subset (seed 2026121801).
    full = report["adaptive_full_validation_forward_subset"]
    for method in ("A1", "A2", "A3"):
        for width in (14, 28, 56):
            for family in ("polynomial", "nonpolynomial"):
                run_id = f"{method}_N{width}_{family}_s2026121801"
                with np.load(V1_ARCHIVE / "checkpoints" / run_id / "06000.npz",
                             allow_pickle=False) as z:
                    w, c = z["w"], z["c"]
                xva = embed(raw_validation, width)
                df = maxdiff(kernel_forward(xva, w, c, 6, method),
                             dense_forward(xva, w, c, 6, method))
                full["max_forward"] = max(full["max_forward"], df)
                full["count"] += 1
                full["cases"].append(run_id)
                fail = fail or df > tol

    # 4) Baseline A0/A4 checkpoints vs original core (and dense model A4).
    base = report["baseline_checkpoints_original_core"]
    samples = [
        ("A0", 14, "polynomial"), ("A0", 56, "nonpolynomial"),
        ("A0", 28, "mixed"), ("A4", 14, "polynomial"),
        ("A4", 28, "nonpolynomial"), ("A4", 56, "mixed"),
    ]
    for method, width, family in samples:
        run_id = f"{method}_N{width}_{family}_s2026121801"
        with np.load(V1_ARCHIVE / "checkpoints" / run_id / "06000.npz",
                     allow_pickle=False) as z:
            w, c = z["w"], z["c"]
        actual_width = w.shape[0]
        x32 = embed(raw_validation[:32], actual_width)
        y32 = family_targets(raw_validation[:32], family)
        invvar = 1.0 / family_targets(raw_train, family).var(axis=0, ddof=0)
        df = maxdiff(kernel_forward(x32, w, c, 6, method), original_rollout(x32, w, 6))
        old_loss, old_gw = original_loss_grad(x32, y32, w, 6, times, invvar)
        new_loss, new_gw, _ = kernel_loss_grad(x32, y32, w, c, 6, times, invvar, method)
        dl = abs(new_loss - old_loss)
        dgw = maxdiff(new_gw, old_gw)
        base["max_forward"] = max(base["max_forward"], df)
        base["max_loss"] = max(base["max_loss"], dl)
        base["max_grad_w"] = max(base["max_grad_w"], dgw)
        base["count"] += 1
        fail = fail or max(df, dl, dgw) > tol

    report["pass"] = not fail
    report["tolerance_checks"] = {
        "adaptive_forward": acc["max_forward"] <= tol,
        "adaptive_loss": acc["max_loss"] <= tol,
        "adaptive_grad_w": acc["max_grad_w"] <= tol,
        "adaptive_grad_c": acc["max_grad_c"] <= tol,
        "adaptive_grad_c_A3_check": acc["max_grad_c_A3_check"] <= tol,
        "full_validation_forward": full["max_forward"] <= tol,
        "baseline_original_core": max(base["max_forward"], base["max_loss"], base["max_grad_w"]) <= tol,
    }
    EXP_OUT.mkdir(parents=True, exist_ok=True)
    out = EXP_OUT / "equivalence.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"pass": report["pass"], "tolerance": tol,
                      "adaptive_count": acc["count"],
                      "max_forward": acc["max_forward"],
                      "max_loss": acc["max_loss"],
                      "max_grad_w": acc["max_grad_w"],
                      "max_grad_c": acc["max_grad_c"],
                      "max_grad_c_A3_check": acc["max_grad_c_A3_check"],
                      "full_val_max_forward": full["max_forward"],
                      "baseline_max": [base["max_forward"], base["max_loss"], base["max_grad_w"]]},
                     indent=2), flush=True)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
