#!/usr/bin/env python3
"""Independent NumPy checks of analytic ARC nonlinear reuse constructions.

No training implementation is imported.  This verifies teacher trajectories,
output-preserving interventions, serial shared quadratic features, and the
Jacobian dimension m(d+K-1) for variable shared features.  Matrix convention is
W[destination, source]; float64 is used throughout.  These are correctness
checks, not speed benchmarks or evidence of autonomous feature discovery.

Run: python check_constructions.py --output construction_checks.csv
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

for _thread_env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_thread_env, "1")

import numpy as np


def phi(z: np.ndarray) -> np.ndarray:
    """Branchwise full activation, independently implemented without autodiff."""
    result = np.empty_like(z)
    lower = z < -0.5
    upper = z > 0.5
    middle = ~(lower | upper)
    result[lower] = -1.0 + 0.625 / (1.0 + 0.8 * (-0.5 - z[lower]))
    result[middle] = z[middle] + 0.5 * z[middle] ** 2
    result[upper] = 1.0 - 0.375 / (1.0 + 4.0 * (z[upper] - 0.5))
    return result


def readout(h: np.ndarray) -> np.ndarray:
    return (h[:, 12] - h[:, 13]) / np.sqrt(2.0)


def rollout(w: np.ndarray, x: np.ndarray, steps: int):
    h = np.zeros((len(x), w.shape[0]), dtype=np.float64)
    h[:, : x.shape[1]] = x
    states, outputs, max_pre = [], [], 0.0
    for _ in range(steps):
        z = h @ w.T
        max_pre = max(max_pre, float(np.max(np.abs(z))))
        h = phi(z)
        states.append(h.copy())
        outputs.append(readout(h))
    return np.stack(outputs, axis=1), states, max_pre


def power_teachers(amplitude: float = 0.5):
    related = np.zeros((14, 14))
    related[12, 0] = amplitude / np.sqrt(2.0)
    related[13, 0] = -amplitude / np.sqrt(2.0)
    related[12, 12:14] = np.sqrt(2.0) / amplitude
    related[13, 12:14] = -np.sqrt(2.0) / amplitude

    unrelated = np.zeros((14, 14))
    unrelated[2, 0], unrelated[3, 0] = 0.5, -0.5
    unrelated[4, 1], unrelated[5, 1] = 0.5, -0.5
    unrelated[6, 4:6], unrelated[7, 4:6] = 2.0, -2.0
    gain = 2.0 * np.sqrt(2.0) * amplitude
    unrelated[12, [2, 3, 6, 7]] = gain
    unrelated[13, [2, 3, 6, 7]] = -gain
    return {"related": related, "unrelated": unrelated}


def symmetric_coordinates(matrix: np.ndarray) -> np.ndarray:
    """Upper triangle with sqrt(2) off-diagonals, preserving Frobenius norm."""
    d = matrix.shape[-1]
    i, j = np.triu_indices(d)
    return matrix[..., i, j] * np.where(i == j, 1.0, np.sqrt(2.0))


def quadratic_coefficients(theta: np.ndarray, coeff: np.ndarray) -> np.ndarray:
    q = np.einsum("ji,kj,jl->kil", theta, coeff, theta)
    return symmetric_coordinates(q).reshape(-1)


def coefficient_jacobian(theta: np.ndarray, coeff: np.ndarray) -> np.ndarray:
    """Analytic Jacobian of Q_k = theta.T diag(c_k) theta."""
    m, d = theta.shape
    k_count = len(coeff)
    columns = []
    eye = np.eye(d)
    for j in range(m):
        for r in range(d):
            symmetric = np.outer(eye[r], theta[j]) + np.outer(theta[j], eye[r])
            differential = coeff[:, j, None, None] * symmetric[None]
            columns.append(symmetric_coordinates(differential).reshape(-1))
    for k in range(k_count):
        for j in range(m):
            differential = np.zeros((k_count, d, d))
            differential[k] = np.outer(theta[j], theta[j])
            columns.append(symmetric_coordinates(differential).reshape(-1))
    return np.stack(columns, axis=1)


def finite_difference_jacobian(theta: np.ndarray, coeff: np.ndarray, step=1e-6):
    shape, size = theta.shape, theta.size
    parameter = np.concatenate((theta.ravel(), coeff.ravel()))

    def evaluate(flat):
        return quadratic_coefficients(flat[:size].reshape(shape), flat[size:].reshape(coeff.shape))

    columns = []
    for i in range(len(parameter)):
        positive, negative = parameter.copy(), parameter.copy()
        positive[i] += step
        negative[i] -= step
        columns.append((evaluate(positive) - evaluate(negative)) / (2.0 * step))
    return np.stack(columns, axis=1)


def main(output_path: Path) -> None:
    rows = []

    def add(check, passed, **values):
        rows.append({"check": check, "status": "PASS" if passed else "FAIL", **values})

    amplitude = 0.5
    rng = np.random.default_rng(3918)
    x = rng.uniform(-1.0, 1.0, (4096, 2))
    x = np.concatenate((x, [[-1, -1], [-1, 1], [1, -1], [1, 1], [0, 0]]))
    for name, w in power_teachers(amplitude).items():
        outputs, states, max_pre = rollout(w, x, 3)
        target = np.stack((amplitude * x[:, 0] ** 2,
                           amplitude * x[:, 0 if name == "related" else 1] ** 4), axis=1)
        errors = np.max(np.abs(outputs[:, 1:3] - target), axis=0)
        add(f"teacher_{name}", max(errors) < 1e-12 and max_pre < 0.5 + 1e-12,
            N=14, d=2, K=2, samples=len(x), seed=3918, nnz=np.count_nonzero(w),
            error_t2=errors[0], error_t3=errors[1], max_abs_error=max(errors),
            max_abs_preact=max_pre, absolute_tolerance=1e-12)

        delta = 1e-6
        h2 = states[1]
        changed = h2.copy()
        changed[:, 12:14] += delta / 2.0
        current_error = np.max(np.abs(readout(changed) - readout(h2)))
        target_change = (2.0 * delta / amplitude) if name == "related" else 0.0
        next_error = np.max(np.abs(readout(phi(changed @ w.T)) - outputs[:, 2] - target_change))
        add(f"output_common_mode_{name}", max(current_error, next_error) < 1e-12,
            N=14, samples=len(x), delta=delta, expected_change=target_change,
            max_abs_error=max(current_error, next_error), absolute_tolerance=1e-12)
        if name == "unrelated":
            changed = h2.copy()
            changed[:, 6:8] += delta / 2.0
            target_change = 4.0 * amplitude * delta
            error = np.max(np.abs(readout(phi(changed @ w.T)) - outputs[:, 2] - target_change))
            add("hidden_common_mode_unrelated", error < 1e-12, N=14, samples=len(x),
                delta=delta, expected_change=target_change, max_abs_error=error,
                absolute_tolerance=1e-12)

    rng = np.random.default_rng(3919)
    theta = np.array([[0.5, 0.0], [0.0, 0.5], [0.25, 0.25]])
    coeff = rng.uniform(-0.4, 0.4, (3, 3))
    feature_pairs = [(2, 3), (4, 5), (6, 7)]
    delay_pairs = [(12, 13), (8, 9), (10, 11)]
    w = np.zeros((14, 14))
    for j, (positive, negative) in enumerate(feature_pairs):
        w[positive, :2], w[negative, :2] = theta[j], -theta[j]
    for k, (positive, negative) in enumerate(delay_pairs):
        for j, pair in enumerate(feature_pairs):
            w[positive, list(pair)] = coeff[k, j] / np.sqrt(2.0)
            w[negative, list(pair)] = -coeff[k, j] / np.sqrt(2.0)
        if k < 2:
            a, b = delay_pairs[k + 1]
            w[positive, a], w[positive, b] = 0.5, -0.5
            w[negative, a], w[negative, b] = -0.5, 0.5
    x = rng.uniform(-1, 1, (4096, 2))
    x = np.concatenate((x, [[-1, -1], [-1, 1], [1, -1], [1, 1], [0, 0]]))
    outputs, _, max_pre = rollout(w, x, 4)
    features = (x @ theta.T) ** 2
    error = np.max(np.abs(outputs[:, 1:] - features @ coeff.T))
    fixed_jacobian = np.kron(np.eye(3), features[:64])
    fixed_rank = np.linalg.matrix_rank(fixed_jacobian)
    add("serial_shared_quadratic", error < 1e-12 and fixed_rank == 9 and max_pre < 0.5 + 1e-12,
        N=14, d=2, m=3, K=3, samples=len(x), seed=3919, nnz=np.count_nonzero(w),
        expected_rank=9, observed_rank=fixed_rank, max_abs_error=error,
        max_abs_preact=max_pre, absolute_tolerance=1e-12)

    rng = np.random.default_rng(3920)
    for d, m, k_count in [(2, 1, 2), (2, 2, 2), (3, 2, 3), (3, 3, 3), (5, 3, 2), (4, 4, 4)]:
        for witness in ("diagonal", "dense"):
            if witness == "diagonal":
                theta = 0.2 * np.eye(m, d)
            else:
                theta = rng.normal(size=(m, d))
                theta *= 0.2 / np.sum(np.abs(theta), axis=1, keepdims=True)
            coeff = rng.uniform(-0.1 / m, 0.1 / m, (k_count, m))
            coeff[0] = 0.1 / m
            coeff[1] = (0.1 / m) * np.linspace(0.2, 1.0, m)
            analytic = coefficient_jacobian(theta, coeff)
            finite = finite_difference_jacobian(theta, coeff)
            fd_error = np.max(np.abs(analytic - finite))
            singular = np.linalg.svd(analytic, compute_uv=False)
            rank_threshold = 1e-10 * singular[0]
            rank = int(np.count_nonzero(singular > rank_threshold))
            expected = m * (d + k_count - 1)
            kernel_error = 0.0
            for j in range(m):
                delta_theta = np.zeros_like(theta)
                delta_coeff = np.zeros_like(coeff)
                delta_theta[j] = theta[j]
                delta_coeff[:, j] = -2.0 * coeff[:, j]
                direction = np.concatenate((delta_theta.ravel(), delta_coeff.ravel()))
                kernel_error = max(kernel_error, float(np.max(np.abs(analytic @ direction))))
            add(f"variable_feature_{witness}", rank == expected and fd_error < 1e-9 and kernel_error < 1e-12,
                d=d, m=m, K=k_count, seed=3920, expected_rank=expected, observed_rank=rank,
                max_abs_error=fd_error, gauge_kernel_error=kernel_error,
                smallest_nonzero_singular=singular[expected - 1], largest_singular=singular[0],
                rank_absolute_threshold=rank_threshold, absolute_tolerance=1e-9)

    # A single PSD form retains rotations of its row-factor as a gauge.
    d, m = 4, 3
    theta = 0.2 * np.eye(m, d)
    coeff = np.full((1, m), 0.1 / m)
    analytic = coefficient_jacobian(theta, coeff)
    finite = finite_difference_jacobian(theta, coeff)
    error = np.max(np.abs(analytic - finite))
    singular = np.linalg.svd(analytic, compute_uv=False)
    rank_threshold = 1e-10 * singular[0]
    rank = int(np.count_nonzero(singular > rank_threshold))
    expected = m * d - m * (m - 1) // 2
    add("single_psd_form_rotation", rank == expected and error < 1e-9,
        d=d, m=m, K=1, expected_rank=expected, observed_rank=rank,
        max_abs_error=error, rank_absolute_threshold=rank_threshold,
        absolute_tolerance=1e-9)

    # Any positive definite first form and symmetric second form share a basis.
    q = rng.normal(size=(3, 3))
    q1 = q.T @ q + np.eye(3)
    q = rng.normal(size=(3, 3))
    q2 = (q + q.T) / 2.0
    eigenvalue, eigenvector = np.linalg.eigh(q1)
    root = (eigenvector * np.sqrt(eigenvalue)) @ eigenvector.T
    inverse_root = (eigenvector / np.sqrt(eigenvalue)) @ eigenvector.T
    diagonal, orthogonal = np.linalg.eigh(inverse_root @ q2 @ inverse_root)
    theta = orthogonal.T @ root
    reconstructed = np.stack((theta.T @ theta, theta.T @ np.diag(diagonal) @ theta))
    error = np.max(np.abs(reconstructed - np.stack((q1, q2))))
    add("two_form_simultaneous_congruence", error < 1e-11, d=3, m=3, K=2,
        seed=3920, max_abs_error=error, absolute_tolerance=1e-11)

    # Fixed absolute L2 threshold, without output-wise standardization.
    k_count = 16
    powers = 2.0 ** np.arange(1, k_count + 1)
    gram = amplitude ** 2 / (powers[:, None] + powers[None, :] + 1.0)
    trace = np.trace(gram)
    epsilon = 0.01
    effective_count = np.count_nonzero(np.linalg.eigvalsh(gram) >= epsilon ** 2)
    upper_bound = amplitude ** 2 / (2.0 * epsilon ** 2)
    add("power_gram_trace_bound", trace < amplitude ** 2 / 2.0 and effective_count < upper_bound,
        K=k_count, gram_trace=trace, trace_upper_bound=amplitude ** 2 / 2.0,
        epsilon=epsilon, observed_rank=effective_count, threshold_count_bound=upper_bound)

    fieldnames = ["check", "status"]
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    failed = [row["check"] for row in rows if row["status"] != "PASS"]
    print(f"{len(rows) - len(failed)}/{len(rows)} checks PASS; saved {output_path}")
    for row in rows:
        if row["check"].startswith("variable_feature_"):
            print(f"{row['check']}: d={row['d']}, m={row['m']}, K={row['K']}, "
                  f"rank={row['observed_rank']}/{row['expected_rank']}, "
                  f"finite_difference_error={row['max_abs_error']:.3e}")
    if failed:
        raise SystemExit("FAIL: " + ", ".join(failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("construction_checks.csv"))
    arguments = parser.parse_args()
    main(arguments.output.resolve())
