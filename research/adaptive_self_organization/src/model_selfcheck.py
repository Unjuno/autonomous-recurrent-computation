"""Deterministic FP64 implementation self-checks; no task learning is run.

Run from the study directory with ``python -m src.model_selfcheck``.
Results are JSON on stdout and failures produce exit status one.  Tolerances
and the numerical-only RNG seed below are fixed before evaluation.  This is
not a replacement for the separately assigned independent Phase 0 verifier.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys

import numpy as np

from .model import BASIS_INDICES, KINDS, N_BASIS, RAW_CENTERS, basis, forward, loss_grad, phi0


SEED = 2026121501
FD_STEP = 1e-6
BASIS_VALUE_ATOL = 2e-15
BASIS_DERIVATIVE_ATOL = 2e-8
PHI_DERIVATIVE_ATOL = 4e-6  # phi0 is C1, not C2, at +/-0.5.
GRAD_ATOL = 2e-7
GRAD_RTOL = 2e-5


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def _close(actual, expected, atol, rtol=0.0):
    actual, expected = np.asarray(actual), np.asarray(expected)
    _require(actual.shape == expected.shape, f"shape mismatch: {actual.shape}, {expected.shape}")
    _require(np.all(np.isfinite(actual)) and np.all(np.isfinite(expected)), "non-finite comparison")
    error = np.abs(actual - expected)
    maximum = float(np.max(error, initial=0.0))
    _require(np.all(error <= atol + rtol * np.abs(expected)), f"maximum absolute error {maximum}")
    return maximum


def _scalar_beta(q):
    """Piecewise polynomial oracle, independent of the vector truncated powers."""
    a = abs(float(q))
    if a < 1.0:
        return (4.0 - 6.0 * a * a + 3.0 * a * a * a) / 6.0
    if a < 2.0:
        return (2.0 - a) ** 3 / 6.0
    return 0.0


def _scalar_basis(z):
    raw = [_scalar_beta((float(z) - float(center)) / 0.5) for center in RAW_CENTERS]
    at_zero = [_scalar_beta(-float(center) / 0.5) for center in RAW_CENTERS]
    return np.array([raw[j] - at_zero[j] / at_zero[4] * raw[4] for j in BASIS_INDICES])


def _activation_check():
    points = np.array([-9.0, -2.3, -0.5001, -0.5, -0.4999, -0.25, 0.0,
                       0.25, 0.4999, 0.5, 0.5001, 1.7, 9.0])
    value, derivative = phi0(points)
    finite_difference = (phi0(points + FD_STEP)[0] - phi0(points - FD_STEP)[0]) / (2.0 * FD_STEP)
    derivative_error = _close(derivative, finite_difference, PHI_DERIVATIVE_ATOL)
    _close(phi0(np.array([-0.5, 0.0, 0.5]))[0], np.array([-0.375, 0.0, 0.625]), 0.0)
    _close(phi0(np.array([-0.5, 0.0, 0.5]))[1], np.array([0.5, 1.0, 1.5]), 0.0)
    scalar_value, scalar_derivative = phi0(0.5)
    _require(scalar_value.shape == () and scalar_derivative.shape == (), "scalar phi0 shape")
    tail_value, tail_derivative = phi0(np.array([-1e308, 1e308]))
    _close(tail_value, np.array([-1.0, 1.0]), 0.0)
    _close(tail_derivative, np.zeros(2), 0.0)
    return {"point_count": len(points), "max_derivative_abs_error": derivative_error,
            "derivative_atol": PHI_DERIVATIVE_ATOL, "join_values_exact": True}


def _basis_check():
    joins = np.arange(-3.0, 3.01, 0.5)
    points = np.unique(np.concatenate((joins, joins - 1e-4, joins + 1e-4,
                                       np.array([-4.0, -2.72, -1.37, -0.13, 0.24, 1.61, 2.89, 4.0]))))
    values, derivatives = basis(points)
    reference = np.stack([_scalar_basis(z) for z in points])
    value_error = _close(values, reference, BASIS_VALUE_ATOL)
    finite_difference = (basis(points + FD_STEP)[0] - basis(points - FD_STEP)[0]) / (2.0 * FD_STEP)
    derivative_error = _close(derivatives, finite_difference, BASIS_DERIVATIVE_ATOL)
    _close(basis(0.0)[0], np.zeros(N_BASIS), 0.0)
    outside = np.array([-1e308, -4.0, -3.0, 3.0, 4.0, 1e308])
    for part in basis(outside):
        _close(part, np.zeros((len(outside), N_BASIS)), 0.0)
    _require(basis(np.empty((2, 0)))[0].shape == (2, 0, N_BASIS), "empty basis shape")
    _require(basis(np.zeros((2, 3)))[0].shape == (2, 3, N_BASIS), "matrix basis shape")
    _require(basis(0.2)[0].shape == (N_BASIS,), "scalar basis shape")
    sampled_basis = basis(np.linspace(-3.0, 3.0, 121))[0]
    singular_values = np.linalg.svd(sampled_basis, compute_uv=False)
    _require(np.linalg.matrix_rank(sampled_basis) == N_BASIS, "correction basis is not rank eight")
    return {"point_count": len(points), "max_value_abs_error": value_error,
            "value_atol": BASIS_VALUE_ATOL, "max_derivative_abs_error": derivative_error,
            "derivative_atol": BASIS_DERIVATIVE_ATOL, "sampled_rank": N_BASIS,
            "smallest_sampled_singular_value": float(singular_values[-1]),
            "origin_and_support_exact": True}


def _reference_module(path):
    spec = importlib.util.spec_from_file_location("_arc_aos_original_core_selfcheck", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load original ARC reference at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _baseline_check(reference):
    rng = np.random.default_rng(SEED + 1)
    batch, width, steps = 4, 17, 5
    x = rng.normal(0.0, 0.6, (batch, width))
    w = rng.normal(0.0, 0.2, (width, width))
    times = np.array([0, 4, -1, 2])
    y = rng.normal(0.0, 0.5, (batch, len(times)))
    invvar = np.array([1.2, 0.8, 2.3, 1.7])
    expected, states, _ = reference.rollout(x, w, steps, keep=True)
    expected_loss, expected_gradient = reference.loss_grad(x, y, w, steps, times, invvar)
    maximum_output_error = maximum_gradient_error = 0.0
    coefficient_norms = {}
    for kind in KINDS:
        rows = 0 if kind in ("A0", "A4") else (1 if kind == "A1" else width)
        c = np.zeros((rows, N_BASIS))
        originals = [a.copy() for a in (x, w, c, y, times, invvar)]
        actual, cache = forward(x, w, c, steps, kind, return_cache=True)
        maximum_output_error = max(maximum_output_error, _close(actual, expected, 0.0))
        _close(forward(x, w, c, steps, kind), expected, 0.0)
        _close(cache["states"], np.stack(states), 0.0)
        _require(cache["preactivations"].shape == (steps, batch, width), "preactivation cache shape")
        _require(cache["basis"].shape == (steps, batch, width, N_BASIS), "basis cache shape")
        _close(cache["basis"], basis(cache["preactivations"])[0], 0.0)
        loss, grad_w, grad_c = loss_grad(x, y, w, c, steps, times, invvar, kind)
        _close(loss, expected_loss, 0.0)
        maximum_gradient_error = max(maximum_gradient_error, _close(grad_w, expected_gradient, 0.0))
        _require(grad_c.shape == c.shape, "coefficient gradient shape")
        if rows:
            coefficient_norms[kind] = float(np.linalg.norm(grad_c))
            _require(coefficient_norms[kind] > 0.0, "zero initialization cannot learn correction")
        for old, new in zip(originals, (x, w, c, y, times, invvar)):
            _close(new, old, 0.0)
    return {"kinds": list(KINDS), "batch": batch, "width": width, "steps": steps,
            "max_output_abs_error": maximum_output_error, "max_weight_gradient_abs_error": maximum_gradient_error,
            "loss_exact": True, "inputs_unchanged": True, "zero_init_coefficient_gradient_norms": coefficient_norms}


def _finite_difference_parameter(function, parameter):
    result = np.empty_like(parameter)
    for index in np.ndindex(parameter.shape):
        high, low = parameter.copy(), parameter.copy()
        high[index] += FD_STEP
        low[index] -= FD_STEP
        result[index] = (function(high) - function(low)) / (2.0 * FD_STEP)
    return result


def _gradient_check(kind):
    rng = np.random.default_rng(SEED + 2)
    batch, width, steps = 3, 14, 4
    x = rng.normal(0.0, 0.7, (batch, width))
    w = rng.normal(0.0, 0.18, (width, width))
    c = rng.normal(0.0, 0.06, (1 if kind == "A1" else width, N_BASIS))
    times = np.array([3, -1, 1])
    y = rng.normal(0.0, 0.4, (batch, len(times)))
    invvar = np.array([1.25, 0.7, 2.0])

    def objective(matrix, coefficients):
        pred = forward(x, matrix, coefficients, steps, kind)
        active = np.flatnonzero(times >= 0)
        return float(np.mean((pred[:, times[active]] - y[:, active]) ** 2 * invvar[active]))

    loss, grad_w, grad_c = loss_grad(x, y, w, c, steps, times, invvar, kind)
    _close(loss, objective(w, c), 0.0)
    numerical_w = _finite_difference_parameter(lambda matrix: objective(matrix, c), w)
    numerical_c = _finite_difference_parameter(lambda coefficients: objective(w, coefficients), c)
    error_w = _close(grad_w, numerical_w, GRAD_ATOL, GRAD_RTOL)
    error_c = _close(grad_c, numerical_c, GRAD_ATOL, GRAD_RTOL)
    # Dropping an inactive teacher must not change the denominator or adjoint.
    active = np.flatnonzero(times >= 0)
    reduced = loss_grad(x, y[:, active], w, c, steps, times[active], invvar[active], kind)
    for original, reduced_part in zip((loss, grad_w, grad_c), reduced):
        _close(original, reduced_part, 0.0)
    return {"kind": kind, "batch": batch, "width": width, "steps": steps,
            "checked_weight_coordinates": w.size, "checked_coefficient_coordinates": c.size,
            "max_weight_gradient_abs_error": error_w, "max_coefficient_gradient_abs_error": error_c,
            "gradient_atol": GRAD_ATOL, "gradient_rtol": GRAD_RTOL,
            "inactive_teacher_equivalence_exact": True}


def _sharing_and_cache_check():
    rng = np.random.default_rng(SEED + 3)
    batch, width, steps = 3, 14, 4
    x = rng.normal(0.0, 0.5, (batch, width))
    w = rng.normal(0.0, 0.2, (width, width))
    shared = rng.normal(0.0, 0.09, (1, N_BASIS))
    per_neuron = np.repeat(shared, width, axis=0)
    y = rng.normal(0.0, 0.3, (batch, 2))
    times, invvar = np.array([0, 3]), np.array([1.1, 0.9])
    loss1, gw1, gc1 = loss_grad(x, y, w, shared, steps, times, invvar, "A1")
    loss2, gw2, gc2 = loss_grad(x, y, w, per_neuron, steps, times, invvar, "A2")
    _close(loss1, loss2, 0.0)
    _close(gw1, gw2, 0.0)
    sharing_error = _close(gc1, gc2.sum(axis=0, keepdims=True), 2e-14)
    original = per_neuron.copy()
    result3 = loss_grad(x, y, w, per_neuron, steps, times, invvar, "A3")
    for expected, actual in zip((loss2, gw2, gc2), result3):
        _close(actual, expected, 0.0)
    frozen_loss, frozen_w, frozen_c = loss_grad(
        x, y, w, per_neuron, steps, times, invvar, "A3", compute_grad_c=False
    )
    _close(frozen_loss, loss2, 0.0)
    frozen_weight_error = _close(frozen_w, gw2, 0.0)
    _close(frozen_c, np.zeros_like(per_neuron), 0.0)
    _close(original, per_neuron, 0.0)
    output, cache = forward(x, w, shared, steps, "A1", return_cache=True)
    for step in range(steps):
        _close(cache["preactivations"][step], cache["states"][step] @ w.T, 0.0)
        z = cache["preactivations"][step]
        base, base_derivative = phi0(z)
        values, derivatives = basis(z)
        _close(cache["states"][step + 1], base + np.sum(values * shared, axis=-1), 0.0)
        _close(cache["activation_derivatives"][step], base_derivative + np.sum(derivatives * shared, axis=-1), 0.0)
    _close(output, (cache["states"][1:, :, 12] - cache["states"][1:, :, 13]).T / np.sqrt(2.0), 0.0)
    _close(forward(np.zeros_like(x), w, shared, steps, "A1"), np.zeros((batch, steps)), 0.0)
    # A permitted correction can leave the original range: no hidden clamp.
    wide_c = np.zeros((1, N_BASIS))
    wide_c[0, 3] = 10.0
    probe_x, probe_w = np.zeros((1, width)), np.zeros((width, width))
    probe_x[0, 0], probe_w[:, 0] = 1.0, -0.5
    _, wide_cache = forward(probe_x, probe_w, wide_c, 1, "A1", return_cache=True)
    _require(np.all(wide_cache["states"][1] > 1.0), "unexpected range projection")
    return {"shared_gradient_sum_max_abs_error": sharing_error, "A3_matches_A2_derivatives": True,
            "A3_coefficients_unchanged": True, "A3_skipped_coefficient_gradient_zero": True,
            "A3_skip_coefficient_gradient_weight_abs_error": frozen_weight_error,
            "one_shot_synchronous_cache_exact": True,
            "readout_exact": True, "no_hidden_range_projection": True}


def _validation_check():
    x, w, c = np.zeros((2, 14)), np.eye(14), np.zeros((1, N_BASIS))
    y, times, invvar = np.zeros((2, 2)), np.array([0, 1]), np.ones(2)
    failures = [
        ("zero_steps", lambda: forward(x, w, c, 0, "A1")),
        ("float_steps", lambda: forward(x, w, c, 2.0, "A1")),
        ("boolean_steps", lambda: forward(x, w, c, True, "A1")),
        ("unknown_kind", lambda: forward(x, w, c, 2, "AX")),
        ("empty_batch", lambda: forward(x[:0], w, c, 2, "A1")),
        ("narrow_width", lambda: forward(x[:, :13], w[:13, :13], c, 2, "A1")),
        ("wrong_weight_shape", lambda: forward(x, w[:, :13], c, 2, "A1")),
        ("wrong_coefficient_shape", lambda: forward(x, w, np.zeros((14, N_BASIS)), 2, "A1")),
        ("baseline_nonempty_coefficients", lambda: forward(x, w, c, 2, "A0")),
        ("complex_input", lambda: forward(x.astype(complex), w, c, 2, "A1")),
        ("nonfinite_input", lambda: forward(x + np.nan, w, c, 2, "A1")),
        ("nonfinite_basis", lambda: basis(np.inf)),
        ("complex_basis", lambda: basis(1.0j)),
        ("duplicate_times", lambda: loss_grad(x, y, w, c, 2, [0, 0], invvar, "A1")),
        ("late_time", lambda: loss_grad(x, y, w, c, 2, [0, 2], invvar, "A1")),
        ("invalid_sentinel", lambda: loss_grad(x, y, w, c, 2, [-2, 1], invvar, "A1")),
        ("no_active_teacher", lambda: loss_grad(x, y, w, c, 2, [-1, -1], invvar, "A1")),
        ("float_times", lambda: loss_grad(x, y, w, c, 2, [0.0, 1.0], invvar, "A1")),
        ("overflowing_unsigned_times", lambda: loss_grad(x, y, w, c, 2, np.array([0, 2**64 - 1], dtype=np.uint64), invvar, "A1")),
        ("nonpositive_invvar", lambda: loss_grad(x, y, w, c, 2, times, [1.0, 0.0], "A1")),
        ("nonfinite_invvar", lambda: loss_grad(x, y, w, c, 2, times, [1.0, np.inf], "A1")),
        ("wrong_target_shape", lambda: loss_grad(x, y[:, :1], w, c, 2, times, invvar, "A1")),
    ]
    for name, operation in failures:
        try:
            operation()
        except ValueError:
            continue
        raise AssertionError(f"{name} was not rejected")
    # Inputs may be finite while matrix multiplication exceeds FP64 range.
    try:
        forward(np.full((1, 14), 1e308), np.full((14, 14), 1e308), np.empty((0, 8)), 1, "A0")
    except FloatingPointError:
        pass
    else:
        raise AssertionError("non-finite preactivation was not rejected")
    return {"invalid_argument_cases": len(failures), "runtime_overflow_rejected": True}


def run_checks(reference_path=None):
    """Return machine-readable results without writing files or training a task."""
    if reference_path is None:
        reference_path = Path(__file__).resolve().parents[3] / "arc" / "core.py"
    reference_path = Path(reference_path).resolve()
    before = hashlib.sha256(reference_path.read_bytes()).hexdigest()
    reference = _reference_module(reference_path)
    checks = [
        ("phi0_scalar_and_derivative", _activation_check),
        ("anchored_basis_values_and_derivatives", _basis_check),
        ("original_core_and_zero_initialization", lambda: _baseline_check(reference)),
        ("A1_complete_coordinate_gradient", lambda: _gradient_check("A1")),
        ("A2_complete_coordinate_gradient", lambda: _gradient_check("A2")),
        ("sharing_frozen_gradient_and_cache", _sharing_and_cache_check),
        ("argument_and_nonfinite_validation", _validation_check),
    ]
    results = []
    for name, check in checks:
        try:
            measurements = check()
        except Exception as error:
            results.append({"name": name, "status": "FAIL", "error": f"{type(error).__name__}: {error}"})
        else:
            results.append({"name": name, "status": "PASS", "measurements": measurements})
    after = hashlib.sha256(reference_path.read_bytes()).hexdigest()
    results.append({"name": "immutable_original_core", "status": "PASS" if before == after else "FAIL",
                    "sha256_before": before, "sha256_after": after})
    return {"status": "PASS" if all(item["status"] == "PASS" for item in results) else "FAIL",
            "python": platform.python_version(), "numpy": np.__version__, "dtype": "float64",
            "rng_seed": SEED, "finite_difference_step": FD_STEP, "reference_path": str(reference_path),
            "checks": results, "task_learning_runs": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="path to the immutable original arc/core.py")
    args = parser.parse_args()
    result = run_checks(args.reference)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
