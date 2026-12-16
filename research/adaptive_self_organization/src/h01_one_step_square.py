"""H01 one-step square v1: zero-learning analytic/numerical verification.

Tests two claims on the frozen ARC architecture with one scalar input, one
synchronous update and the fixed readout (h[12]-h[13])/sqrt(2):

F1  The fixed bounded piecewise-quadratic activation cannot produce a pure
    u^2 on an interval around 0, because the linear and quadratic readout
    coefficients are tied.
A1  The A2 anchored compact-cubic adaptive activation can produce u^2 to FP64
    precision on u in [-0.5, 0.5] in one update.

No training, no optimizer, no new learning attempts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arc.core import activation  # noqa: E402
from src.model_kernel_v1 import forward as kernel_forward  # noqa: E402

WIDTH = 14
READ = (12, 13)
SQRT2 = float(np.sqrt(2.0))
GRID_N = 1001
GRID_LO, GRID_HI = -0.5, 0.5
SEARCH_LO, SEARCH_HI, SEARCH_N = -4.0, 4.0, 201
DESIGN_U = np.array([-0.5, -0.25, 0.25, 0.5], dtype=np.float64)
OUT_DIR = ROOT / "experiments" / "h01_one_step_square_v1"


def text_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def fixed_readout(u: np.ndarray, a: float, b: float) -> np.ndarray:
    """Fixed activation, one update, h0[0]=u/2, W[12,0]=a, W[13,0]=b."""
    z12 = a * u / 2.0
    z13 = b * u / 2.0
    h12, _ = activation(z12)
    h13, _ = activation(z13)
    return (h12 - h13) / SQRT2


def best_fixed_witness(u: np.ndarray) -> tuple[float, float, float]:
    grid = np.linspace(SEARCH_LO, SEARCH_HI, SEARCH_N)
    best_err = float("inf")
    best = (0.0, 0.0)
    target = u * u
    for a in grid:
        z12 = a * u / 2.0
        h12, _ = activation(z12)
        for b in grid:
            h13, _ = activation(b * u / 2.0)
            err = float(np.max(np.abs((h12 - h13) / SQRT2 - target)))
            if err < best_err:
                best_err = err
                best = (float(a), float(b))
    return best_err, best[0], best[1]


def build_network(c12: np.ndarray, a: float, b: float, width: int = WIDTH) -> tuple[np.ndarray, np.ndarray]:
    w = np.zeros((width, width), dtype=np.float64)
    w[READ[0], 0] = a
    w[READ[1], 0] = b
    c = np.zeros((width, 8), dtype=np.float64)
    c[READ[0]] = c12
    return w, c


def adaptive_output(u: np.ndarray, c12: np.ndarray, a: float, b: float) -> np.ndarray:
    w, c = build_network(c12, a, b)
    x = np.zeros((len(u), WIDTH), dtype=np.float64)
    x[:, 0] = u / 2.0
    return kernel_forward(x, w, c, 1, "A2")[:, 0]


def solve_adaptive() -> dict:
    """Solve for c12 so the one-step output equals u^2 on the central interval."""
    a = b = 1.0
    w0, c0 = build_network(np.zeros(8), a, b)
    xd = np.zeros((len(DESIGN_U), WIDTH), dtype=np.float64)
    xd[:, 0] = DESIGN_U / 2.0
    base = kernel_forward(xd, w0, c0, 1, "A2")[:, 0]
    design_matrix = np.zeros((len(DESIGN_U), 8), dtype=np.float64)
    for k in range(8):
        c12 = np.zeros(8, dtype=np.float64)
        c12[k] = 1.0
        wk, ck = build_network(c12, a, b)
        design_matrix[:, k] = kernel_forward(xd, wk, ck, 1, "A2")[:, 0] - base
    target = DESIGN_U ** 2 - base
    sol, residuals, rank, singular = np.linalg.lstsq(design_matrix, target, rcond=None)
    return {
        "a": a,
        "b": b,
        "c12": [float(v) for v in sol],
        "design_matrix_rank": int(rank),
        "design_singular_values": [float(v) for v in singular],
        "design_residual_max": float(np.max(np.abs(design_matrix @ sol - target))),
    }


def cubic_fit(u: np.ndarray, y: np.ndarray) -> list[float]:
    """Ascending-power cubic coefficients fitted on the grid (diagnostic only)."""
    return [float(v) for v in np.polyfit(u, y, 3)[::-1]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    u = np.linspace(GRID_LO, GRID_HI, GRID_N, dtype=np.float64)
    target = u * u

    fixed_err, fixed_a, fixed_b = best_fixed_witness(u)
    fixed_y = fixed_readout(u, fixed_a, fixed_b)

    # Central-region coefficient identity: on |z|<=0.5 the fixed activation is
    # z + z^2/2, so the readout is A*u + B*u^2 with A=(a-b)/(2*sqrt2) and
    # B=(a^2-b^2)/(8*sqrt2). Pure u^2 requires A=0 and B=1, i.e. a=b and
    # a^2-b^2 != 0, which is impossible.
    fixed_identity = {
        "linear_coefficient": "(a-b)/(2*sqrt(2))",
        "quadratic_coefficient": "(a^2-b^2)/(8*sqrt(2))",
        "pure_square_requires": "a=b and a^2-b^2 != 0",
        "contradiction": True,
    }

    adaptive = solve_adaptive()
    c12 = np.asarray(adaptive["c12"], dtype=np.float64)
    adaptive_y = adaptive_output(u, c12, adaptive["a"], adaptive["b"])
    adaptive_err = float(np.max(np.abs(adaptive_y - target)))
    preact_max = float(np.max(np.abs(u / 2.0)))
    taylor = cubic_fit(u, adaptive_y)

    # Check the central formula numerically at the design points too.
    central_u = np.linspace(-0.9, 0.9, 19)
    central_formula = ((fixed_a - fixed_b) * central_u / (2.0 * SQRT2)
                       + (fixed_a ** 2 - fixed_b ** 2) * central_u ** 2 / (8.0 * SQRT2))
    central_activation = fixed_readout(central_u, fixed_a, fixed_b)
    # The formula only applies where both preactivations are central; restrict.
    central_mask = (np.abs(fixed_a * central_u / 2.0) <= 0.5) & (np.abs(fixed_b * central_u / 2.0) <= 0.5)
    formula_max_diff = float(np.max(np.abs(central_formula[central_mask]
                                            - central_activation[central_mask]))) if central_mask.any() else 0.0

    f1_pass = bool(fixed_identity["contradiction"] and fixed_err > 1e-6)
    a1_pass = bool(adaptive_err <= 1e-12 and preact_max <= 0.5
                   and abs(taylor[0]) <= 1e-12 and abs(taylor[1]) <= 1e-12
                   and abs(taylor[2] - 1.0) <= 1e-9 and abs(taylor[3]) <= 1e-9)
    verdict = ("FIXED_ONE_STEP_PURE_SQUARE_IMPOSSIBLE; "
               "ADAPTIVE_ONE_STEP_SQUARE_EXACT_FP64"
               if f1_pass and a1_pass else
               "INCONCLUSIVE_OR_FAIL: fixed_pass=%s adaptive_pass=%s" % (f1_pass, a1_pass))

    result = {
        "study": "ARC-AOS",
        "version": "h01_one_step_square_v1",
        "kind": "zero_new_learning_analytic_numerical_verification",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "width": WIDTH,
        "grid": {"n": GRID_N, "low": GRID_LO, "high": GRID_HI},
        "readout": "(h[12]-h[13])/sqrt(2)",
        "input": "h0[0]=u/2, all other input coordinates zero",
        "fixed": {
            "claim": "one update cannot realize pure u^2 on an interval around 0",
            "search_grid": {"low": SEARCH_LO, "high": SEARCH_HI, "n": SEARCH_N},
            "best_a": fixed_a,
            "best_b": fixed_b,
            "best_max_abs_error": fixed_err,
            "central_region_identity": fixed_identity,
            "central_formula_max_diff": formula_max_diff,
            "pass": f1_pass,
        },
        "adaptive": {
            "claim": "one update realizes u^2 on [-0.5,0.5] to FP64 precision",
            "kernel": "K1 local-support anchored compact-cubic spline, A2",
            "a": adaptive["a"],
            "b": adaptive["b"],
            "c12": adaptive["c12"],
            "c12_l2": float(np.linalg.norm(c12)),
            "design_matrix_rank": adaptive["design_matrix_rank"],
            "design_singular_values": adaptive["design_singular_values"],
            "design_residual_max": adaptive["design_residual_max"],
            "max_abs_error": adaptive_err,
            "preactivation_max_abs": preact_max,
            "fitted_cubic_coefficients_ascending": taylor,
            "pass": a1_pass,
        },
        "verdict": verdict,
        "new_learning_attempts": 0,
        "limits": ("One scalar input, one update, one bounded interval. The "
                   "construction is a witness, not a claim that training finds "
                   "it or that cost improves. No circuit-sharing or "
                   "architecture-superiority claim."),
    }

    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (out / "grid.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["u", "target_u2", "fixed_readout", "fixed_error",
                         "adaptive_readout", "adaptive_error"])
        for i in range(GRID_N):
            writer.writerow([f"{u[i]:.17g}", f"{target[i]:.17g}",
                             f"{fixed_y[i]:.17g}", f"{fixed_y[i] - target[i]:.17g}",
                             f"{adaptive_y[i]:.17g}", f"{adaptive_y[i] - target[i]:.17g}"])

    print(json.dumps({
        "verdict": verdict,
        "fixed_best_max_abs_error": fixed_err,
        "fixed_best_a_b": [fixed_a, fixed_b],
        "adaptive_max_abs_error": adaptive_err,
        "adaptive_taylor": taylor,
        "artifacts": [str(out / "result.json"), str(out / "grid.csv")],
    }, indent=2), flush=True)
    return 0 if (f1_pass and a1_pass) else 1


if __name__ == "__main__":
    raise SystemExit(main())
