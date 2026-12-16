"""Zero-new-learning engineering benchmark for kernel K1 (pre-run diagnostic).

Uses fixed frozen Phase 1 v1 checkpoints and one BLAS thread.  This is not a
task-learning experiment and cannot change any gate or verdict; actual
kernel-v1 learning cost is measured only by its preregistered runner.

CPU timings use adaptive repetition counts so that every measurement spans
several Windows process-time clock ticks (about 15.625 ms); short fixed
repetition counts can otherwise quantize to zero.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from arc.core import loss_grad as original_loss_grad  # noqa: E402
from arc.core import rollout as original_rollout  # noqa: E402
from src.model import forward as dense_forward  # noqa: E402
from src.model import loss_grad as dense_loss_grad  # noqa: E402
from src.model_kernel_v1 import forward as kernel_forward  # noqa: E402
from src.model_kernel_v1 import loss_grad as kernel_loss_grad  # noqa: E402
from src.phase1_runner import ACTIVE_TIMES, embed, family_targets  # noqa: E402

EXP_OUT = ROOT / "experiments" / "phase_01_kernel_v1"
V1_ARCHIVE = Path.home() / "ARC_Library" / "ARC_AOS_phase1_v1"
BENCH_SEED = 2026121801
HORIZON = 6


def timed_cpu(fn, min_total: float = 0.25, warm: int = 3) -> float:
    """Return mean CPU seconds per call using enough reps to beat clock ticks."""
    for _ in range(warm):
        fn()
    t0 = time.process_time()
    elapsed = 0.0
    reps = 0
    while elapsed < min_total or reps < 1:
        fn()
        reps += 1
        elapsed = time.process_time() - t0
        if not np.isfinite(elapsed):
            raise RuntimeError("non-finite timing")
    if not (elapsed > 0.0):
        raise RuntimeError("nonpositive timing")
    return elapsed / reps


def main() -> int:
    with np.load(V1_ARCHIVE / "data" / "explore.npz", allow_pickle=False) as d:
        raw_train = d["raw_train"]
        raw_validation = d["raw_validation"]
    times = ACTIVE_TIMES
    rows = []
    for family in ("polynomial", "nonpolynomial", "recurrent", "mixed"):
        y = family_targets(raw_train, family)
        invvar = 1.0 / y.var(axis=0, ddof=0)
        y32 = y[:32]
        for cell_width in (14, 28, 56):
            matched = {14: 18, 28: 32, 56: 60}[cell_width]
            for method in ("A0", "A1", "A2", "A3", "A4"):
                actual_width = matched if method == "A4" else cell_width
                run_id = f"{method}_N{cell_width}_{family}_s{BENCH_SEED}"
                path = V1_ARCHIVE / "checkpoints" / run_id / "06000.npz"
                with np.load(path, allow_pickle=False) as z:
                    w, c = z["w"], z["c"]
                x32 = embed(raw_train[:32], actual_width)
                x_eval_tr = embed(raw_train, actual_width)
                x_eval_va = embed(raw_validation, actual_width)
                baseline_step = timed_cpu(
                    lambda: original_loss_grad(x32, y32, w, HORIZON, times, invvar))
                baseline_eval_tr = timed_cpu(
                    lambda: original_rollout(x_eval_tr, w, HORIZON))
                baseline_eval_va = timed_cpu(
                    lambda: original_rollout(x_eval_va, w, HORIZON))
                baseline_eval = baseline_eval_tr + baseline_eval_va
                if method in ("A0", "A4"):
                    dense_step = kernel_step = dense_eval = kernel_eval = None
                else:
                    compute_gc = method != "A3"
                    dense_step = timed_cpu(
                        lambda: dense_loss_grad(x32, y32, w, c, HORIZON, times, invvar,
                                                method, compute_grad_c=compute_gc))
                    kernel_step = timed_cpu(
                        lambda: kernel_loss_grad(x32, y32, w, c, HORIZON, times, invvar,
                                                 method, compute_grad_c=compute_gc))
                    dense_eval = (
                        timed_cpu(lambda: dense_forward(x_eval_tr, w, c, HORIZON, method))
                        + timed_cpu(lambda: dense_forward(x_eval_va, w, c, HORIZON, method)))
                    kernel_eval = (
                        timed_cpu(lambda: kernel_forward(x_eval_tr, w, c, HORIZON, method))
                        + timed_cpu(lambda: kernel_forward(x_eval_va, w, c, HORIZON, method)))
                row = {
                    "method": method, "cell_width": cell_width,
                    "actual_width": actual_width, "family": family,
                    "run_id": run_id,
                    "baseline_step_ms": baseline_step * 1e3,
                    "dense_step_ms": None if dense_step is None else dense_step * 1e3,
                    "kernel_step_ms": None if kernel_step is None else kernel_step * 1e3,
                    "kernel_step_vs_baseline": None if kernel_step is None else kernel_step / baseline_step,
                    "dense_step_vs_baseline": None if dense_step is None else dense_step / baseline_step,
                    "baseline_eval_ms": baseline_eval * 1e3,
                    "dense_eval_ms": None if dense_eval is None else dense_eval * 1e3,
                    "kernel_eval_ms": None if kernel_eval is None else kernel_eval * 1e3,
                    "kernel_eval_vs_baseline": None if kernel_eval is None else kernel_eval / baseline_eval,
                    "dense_eval_vs_baseline": None if dense_eval is None else dense_eval / baseline_eval,
                }
                rows.append(row)
                print(json.dumps({"done": run_id,
                                  "kernel_step_ms": None if kernel_step is None else round(kernel_step * 1e3, 4),
                                  "kernel_step_ratio": None if kernel_step is None else round(kernel_step / baseline_step, 3),
                                  "kernel_eval_ratio": None if kernel_eval is None else round(kernel_eval / baseline_eval, 3)}),
                      flush=True)
    EXP_OUT.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with (EXP_OUT / "benchmark.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "version": "phase1_kernel_v1",
        "new_learning_attempts": 0,
        "seed": BENCH_SEED,
        "checkpoint_update": 6000,
        "note": ("Engineering microbenchmark on frozen Phase 1 v1 checkpoints; "
                 "not a new study outcome, cannot change any gate, and projected "
                 "costs are not measured new-run performance."),
        "median_kernel_step_ratio_vs_baseline": {},
        "median_dense_step_ratio_vs_baseline": {},
        "median_kernel_eval_ratio_vs_baseline": {},
        "median_dense_eval_ratio_vs_baseline": {},
    }
    for width in (14, 28, 56):
        adaptive = [r for r in rows if r["cell_width"] == width and r["kernel_step_ms"] is not None]
        for key, field in (
            ("median_kernel_step_ratio_vs_baseline", "kernel_step_vs_baseline"),
            ("median_dense_step_ratio_vs_baseline", "dense_step_vs_baseline"),
            ("median_kernel_eval_ratio_vs_baseline", "kernel_eval_vs_baseline"),
            ("median_dense_eval_ratio_vs_baseline", "dense_eval_vs_baseline"),
        ):
            summary[key][str(width)] = float(np.median([r[field] for r in adaptive]))
    (EXP_OUT / "benchmark.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
