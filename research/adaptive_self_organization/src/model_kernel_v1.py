"""Local-support piecewise-cubic kernel (K1) for the ARC-AOS spline engine.

This module is the implementation studied in the separately preregistered
Phase 1 kernel v1 version.  It is mathematically the same anchored compact
cubic-spline correction as ``src/model.py`` (not a change of model, losses,
optimizer or protocol), but evaluates each point on its local support interval
instead of constructing the full 9-element cardinal B-spline tensor.

The eight learned coefficients ``c`` map to nine effective raw spline
coefficients (the origin-anchored correction is represented by one dependent
raw coefficient at index 4).  For each neuron and each of 12 half-unit
intervals, the four nonzero raw-spline weights form a cubic polynomial
``((C3*t + C2)*t + C1)*t + C0`` with ``u = 2*z + 4``, ``m = floor(u)``,
``q = m + 2`` and ``t = u - m``.  Outside ``[-3, 3]`` the correction and its
derivative are exactly zero.  Reverse-mode contraction uses the same local
cubic coefficients and scatters coefficient adjoints with ``np.bincount``.

All inputs and outputs are validated FP64 finite real arrays.  Floating-point
rounding can differ at the ~1e-15 level from the dense-basis implementation;
the two implementations are verified against each other before any learning
run at a predeclared tolerance of 1e-12.
"""

from __future__ import annotations

import numpy as np

from .model import (
    ANCHOR_WEIGHTS,
    BASIS_INDICES,
    KINDS,
    N_BASIS,
    READ,
    SQRT2,
    _finite_computation,
    _inputs,
    _phi0,
    _teachers,
)

_INV6 = 1.0 / 6.0
_INTERVALS = 12
_BASIS_COLUMNS = tuple(BASIS_INDICES)
_BASIS_K = np.arange(9, dtype=np.intp)


def _phi0_value(z: np.ndarray) -> np.ndarray:
    """Value part of src.model._phi0 with the identical arithmetic."""
    h = np.empty_like(z)
    lo, hi = z < -0.5, z > 0.5
    mid = ~(lo | hi)
    with np.errstate(over="ignore"):
        q = 1.0 + 0.8 * (-0.5 - z[lo])
        h[lo] = -1.0 + 0.625 / q
        q = 1.0 + 4.0 * (z[hi] - 0.5)
        h[hi] = 1.0 - 0.375 / q
        h[mid] = z[mid] + 0.5 * z[mid] ** 2
    return h


def _poly_coeffs(c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return flattened local cubic coefficients C0..C3 from anchored c.

    Rows are either 1 (shared A1) or width (A2/A3).  Flat index layout is
    ``neuron * 12 + interval`` for per-neuron coefficients and ``interval`` for
    shared coefficients.
    """
    rows = c.shape[0]
    a9 = np.zeros((rows, 9), dtype=np.float64)
    for k, raw_index in enumerate(_BASIS_COLUMNS):
        a9[:, raw_index] = c[:, k]
    a9[:, 4] = -0.25 * (c[:, 3] + c[:, 4])
    apad = np.zeros((rows, 15), dtype=np.float64)
    apad[:, 3:12] = a9
    g0, g1, g2, g3 = apad[:, 0:12], apad[:, 1:13], apad[:, 2:14], apad[:, 3:15]
    c0 = (g0 + 4.0 * g1 + g2) * _INV6
    c1 = 0.5 * (g2 - g0)
    c2 = 0.5 * (g0 - 2.0 * g1 + g2)
    c3 = (-g0 + 3.0 * g1 - 3.0 * g2 + g3) * _INV6
    return tuple(np.ascontiguousarray(a).reshape(-1) for a in (c0, c1, c2, c3))


def _index_base(width: int, rows: int) -> np.ndarray:
    if rows == 1:
        return np.array([[2]], dtype=np.intp)
    return (np.arange(width, dtype=np.intp) * _INTERVALS + 2)[None, :]


def _interval_data(z: np.ndarray, base: np.ndarray,
                   c0f: np.ndarray, c1f: np.ndarray, c2f: np.ndarray, c3f: np.ndarray,
                   need_derivative: bool):
    """Evaluate local cubic correction (and optionally derivative) at z."""
    with np.errstate(over="ignore", invalid="ignore"):
        u = 2.0 * z + 4.0
    uc = np.clip(u, -2.0, 10.0)
    m = np.minimum(np.floor(uc), 9.0)
    qflat = m.astype(np.intp) + base
    t = uc - m
    c0, c1, c2, c3 = c0f.take(qflat), c1f.take(qflat), c2f.take(qflat), c3f.take(qflat)
    poly = ((c3 * t + c2) * t + c1) * t + c0
    if not need_derivative:
        return poly, qflat, t
    dpoly = 2.0 * ((3.0 * c3 * t + 2.0 * c2) * t + c1)
    return poly, dpoly, qflat, t


def _raw_grad_from_bins(g0, g1, g2, g3, width):
    """Convert interval coefficient adjoints to gradients for raw indices 0..8."""
    k = _BASIS_K
    raw = (g0[:, k + 3] + 4.0 * g0[:, k + 2] + g0[:, k + 1]) * _INV6
    raw += (-g1[:, k + 3] + g1[:, k + 1]) * 0.5
    raw += (g2[:, k + 3] - 2.0 * g2[:, k + 2] + g2[:, k + 1]) * 0.5
    raw += (-g3[:, k + 3] + 3.0 * g3[:, k + 2] - 3.0 * g3[:, k + 1] + g3[:, k]) * _INV6
    return raw


def forward(x, w, c, steps, kind):
    """One-shot input, synchronous dense updates, fixed readout (K1 kernel)."""
    x, w, c, steps = _inputs(x, w, c, steps, kind)
    batch, width = x.shape
    adaptive = kind in ("A1", "A2", "A3")
    outputs = np.empty((batch, steps), dtype=np.float64)
    if adaptive:
        c0f, c1f, c2f, c3f = _poly_coeffs(c)
        base = _index_base(width, c.shape[0])
    h = x
    for step in range(steps):
        with np.errstate(over="ignore", invalid="ignore"):
            z = h @ w.T
        _finite_computation(z, "preactivation")
        if adaptive:
            h = _phi0_value(z)
            poly, _, _ = _interval_data(z, base, c0f, c1f, c2f, c3f, False)
            h = h + poly
        else:
            h = _phi0_value(z)
        outputs[:, step] = (h[:, READ[0]] - h[:, READ[1]]) / SQRT2
    _finite_computation(outputs, "readout")
    return outputs


def loss_grad(x, y, w, c, steps, times, invvar, kind, compute_grad_c=True):
    """Return (mean active NMSE, grad_w, grad_c) using K1 local cubic kernel."""
    x, w, c, steps = _inputs(x, w, c, steps, kind)
    y, _, invvar, use, active_times = _teachers(y, times, invvar, len(x), steps)
    batch, width = x.shape
    adaptive = kind in ("A1", "A2", "A3")
    if adaptive:
        c0f, c1f, c2f, c3f = _poly_coeffs(c)
        rows = c.shape[0]
        base = _index_base(width, rows)
    outputs = np.empty((batch, steps), dtype=np.float64)
    states = np.empty((steps + 1, batch, width), dtype=np.float64)
    states[0] = x
    aders = np.empty((steps, batch, width), dtype=np.float64)
    qs = np.empty((steps, batch, width), dtype=np.intp)
    ts = np.empty((steps, batch, width), dtype=np.float64)
    h = x
    for step in range(steps):
        with np.errstate(over="ignore", invalid="ignore"):
            z = h @ w.T
        _finite_computation(z, "preactivation")
        h0, d0 = _phi0(z)
        if adaptive:
            poly, dpoly, qflat, t = _interval_data(
                z, base, c0f, c1f, c2f, c3f, True)
            h = h0 + poly
            derivative = d0 + dpoly
            qs[step] = qflat
            ts[step] = t
        else:
            h, derivative = h0, d0
        outputs[:, step] = (h[:, READ[0]] - h[:, READ[1]]) / SQRT2
        states[step + 1] = h
        aders[step] = derivative
    _finite_computation(outputs, "readout")
    with np.errstate(over="ignore", invalid="ignore"):
        residual = outputs[:, active_times] - y[:, use]
        loss = float(np.mean(residual**2 * invvar[use]))
        direct = np.zeros_like(outputs)
        direct[:, active_times] = (
            2.0 * residual * invvar[use] / (batch * len(use) * SQRT2)
        )
    _finite_computation(loss, "loss")
    _finite_computation(direct, "readout adjoint")
    grad_w, grad_c = np.zeros_like(w), np.zeros_like(c)
    adjoint = np.zeros_like(x)
    do_gc = bool(compute_grad_c and adaptive)
    adjoints = np.empty((steps, batch, width), dtype=np.float64) if do_gc else None
    with np.errstate(over="ignore", invalid="ignore"):
        for step in range(steps - 1, -1, -1):
            adjoint[:, READ[0]] += direct[:, step]
            adjoint[:, READ[1]] -= direct[:, step]
            if do_gc:
                adjoints[step] = adjoint
            dz = adjoint * aders[step]
            grad_w += dz.T @ states[step]
            adjoint = dz @ w
    if do_gc:
        q_flat = qs.ravel()
        t_flat = ts.ravel()
        a_flat = adjoints.ravel()
        t2 = t_flat * t_flat
        t3 = t2 * t_flat
        if rows == 1:
            g0 = np.bincount(q_flat, weights=a_flat, minlength=_INTERVALS).reshape(1, _INTERVALS)
            g1 = np.bincount(q_flat, weights=a_flat * t_flat, minlength=_INTERVALS).reshape(1, _INTERVALS)
            g2 = np.bincount(q_flat, weights=a_flat * t2, minlength=_INTERVALS).reshape(1, _INTERVALS)
            g3 = np.bincount(q_flat, weights=a_flat * t3, minlength=_INTERVALS).reshape(1, _INTERVALS)
        else:
            n_bins = width * _INTERVALS
            g0 = np.bincount(q_flat, weights=a_flat, minlength=n_bins).reshape(width, _INTERVALS)
            g1 = np.bincount(q_flat, weights=a_flat * t_flat, minlength=n_bins).reshape(width, _INTERVALS)
            g2 = np.bincount(q_flat, weights=a_flat * t2, minlength=n_bins).reshape(width, _INTERVALS)
            g3 = np.bincount(q_flat, weights=a_flat * t3, minlength=n_bins).reshape(width, _INTERVALS)
        raw = _raw_grad_from_bins(g0, g1, g2, g3, width)
        gc_full = raw[:, _BASIS_COLUMNS] - raw[:, 4, None] * ANCHOR_WEIGHTS
        if rows == 1:
            grad_c[0] = gc_full[0]
        else:
            grad_c += gc_full
    _finite_computation(grad_w, "weight gradient")
    _finite_computation(grad_c, "coefficient gradient")
    return loss, grad_w, grad_c


__all__ = ["forward", "loss_grad", "KINDS", "N_BASIS", "READ", "SQRT2"]
