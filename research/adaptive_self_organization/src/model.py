"""FP64 NumPy engine for the ARC adaptive-self-organization comparison.

The recurrent matrix is dense, may be asymmetric, includes self-connections,
and is reused at every internal time.  Input is supplied only as the initial
state.  Output column zero reads state one, using the fixed coordinates 12/13.

A0/A4 use the original ARC activation; A1 adds one shared eight-coefficient
correction; A2/A3 add one correction per neuron.  A3's coefficients are frozen
by the caller's optimizer, not by the mathematical derivative computed here.
No coefficient projection, clipping, regularizer, or hidden-state target is
part of this engine.  Corrections preserve the origin and the original tails,
but need not preserve monotonicity or the original activation's value range.

All inputs, states, parameters, outputs, and losses are dimensionless.  Arrays
are evaluated in NumPy float64, without reliance on accelerator or quantized
backends.  See ``model_selfcheck`` for focused numerical checks; these checks
are not the independent Phase 0 verification or a task-learning experiment.
"""

from __future__ import annotations

import operator

import numpy as np


READ = (12, 13)
SQRT2 = np.sqrt(2.0)
N_BASIS = 8
KINDS = ("A0", "A1", "A2", "A3", "A4")
SPACING = 0.5
RAW_CENTERS = np.arange(-2.0, 2.01, SPACING, dtype=np.float64)
BASIS_INDICES = (0, 1, 2, 3, 5, 6, 7, 8)
# psi_j(0) / psi_4(0), in BASIS_INDICES order.  Only adjacent splines
# have a nonzero value at the origin; (1/6)/(2/3) is exactly 1/4.
ANCHOR_WEIGHTS = np.array([0.0, 0.0, 0.0, 0.25, 0.25, 0.0, 0.0, 0.0])
RAW_CENTERS.setflags(write=False)
ANCHOR_WEIGHTS.setflags(write=False)


def _real64(value, name):
    """Require finite real numeric data, without silently discarding complex parts."""
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
        raise ValueError(f"{name} must contain real numeric values")
    array = np.asarray(array, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _phi0(z):
    """Original arc/core.py arithmetic on an already validated FP64 array."""
    h = np.empty_like(z)
    d = np.empty_like(z)
    lo, hi = z < -0.5, z > 0.5
    mid = ~(lo | hi)
    # Overflow in q or q**2 at a finite extreme tail is harmless: the
    # corresponding reciprocal tends to zero.  Keep the reference arithmetic.
    with np.errstate(over="ignore"):
        q = 1.0 + 0.8 * (-0.5 - z[lo])
        h[lo], d[lo] = -1.0 + 0.625 / q, 0.5 / q**2
        q = 1.0 + 4.0 * (z[hi] - 0.5)
        h[hi], d[hi] = 1.0 - 0.375 / q, 1.5 / q**2
        h[mid], d[mid] = z[mid] + 0.5 * z[mid]**2, 1.0 + z[mid]
    return h, d


def phi0(z):
    """Return the exact original piecewise activation and its first derivative.

    Scalar input gives two zero-dimensional arrays.  Real numeric inputs are
    converted to float64.  The rational tails and central quadratic match
    ``../../arc/core.py``; the original file is neither imported nor modified.
    """
    return _phi0(_real64(z, "z"))


def _basis(z):
    """Evaluate the specified anchored cubic basis on finite FP64 input."""
    # Finite extreme z can overflow during scaling.  Its scaled distance is
    # then infinite and the compact-support expression below gives exact zero.
    with np.errstate(over="ignore"):
        q = (z[..., None] - RAW_CENTERS) / SPACING
    magnitude = np.abs(q)
    outer = np.maximum(2.0 - magnitude, 0.0)
    inner = np.maximum(1.0 - magnitude, 0.0)
    outer2, inner2 = outer * outer, inner * inner
    raw = (outer2 * outer - 4.0 * inner2 * inner) / 6.0
    raw_d = (2.0 * inner2 - 0.5 * outer2) * np.sign(q) / SPACING
    values = raw[..., BASIS_INDICES] - raw[..., 4, None] * ANCHOR_WEIGHTS
    derivatives = raw_d[..., BASIS_INDICES] - raw_d[..., 4, None] * ANCHOR_WEIGHTS
    return values, derivatives


def basis(z):
    """Return ``(values, derivatives)``, each with shape ``z.shape + (8,)``.

    The nine raw cardinal cubic splines have centers -2,-1.5,...,2 and
    spacing 0.5.  Raw index 4 is removed; the other eight are anchored by
    subtracting their value-at-zero ratio times raw index 4.  Column order
    is raw indices (0,1,2,3,5,6,7,8).  Every basis function is C2, vanishes
    at zero, and has support within [-3,3].  The returned derivative is
    with respect to z, including the reciprocal-spacing factor.
    """
    return _basis(_real64(z, "z"))


def _inputs(x, w, c, steps, kind):
    if not isinstance(kind, str) or kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if isinstance(steps, (bool, np.bool_)):
        raise ValueError("steps must be a positive integer")
    try:
        steps = operator.index(steps)
    except TypeError as error:
        raise ValueError("steps must be a positive integer") from error
    if steps < 1:
        raise ValueError("steps must be a positive integer")
    x, w, c = _real64(x, "x"), _real64(w, "w"), _real64(c, "c")
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 14:
        raise ValueError("expected nonempty x[batch,N] with N>=14")
    width = x.shape[1]
    if w.shape != (width, width):
        raise ValueError("expected dense w[N,N]")
    rows = 0 if kind in ("A0", "A4") else (1 if kind == "A1" else width)
    if c.shape != (rows, N_BASIS):
        raise ValueError(f"{kind} requires c.shape == ({rows}, {N_BASIS})")
    return x, w, c, steps


def _finite_computation(array, name):
    if not np.all(np.isfinite(array)):
        raise FloatingPointError(f"non-finite {name}")


def _rollout(x, w, c, steps, kind, keep, diagnostic_basis=False):
    """Validated recurrence; training need not evaluate unused A0/A4 splines."""
    batch, width = x.shape
    adaptive = kind in ("A1", "A2", "A3")
    outputs = np.empty((batch, steps), dtype=np.float64)
    cache = None
    if keep:
        cache = {
            "states": np.empty((steps + 1, batch, width), dtype=np.float64),
            "preactivations": np.empty((steps, batch, width), dtype=np.float64),
            "activation_derivatives": np.empty((steps, batch, width), dtype=np.float64),
            "basis": (
                np.empty((steps, batch, width, N_BASIS), dtype=np.float64)
                if adaptive or diagnostic_basis else None
            ),
        }
        cache["states"][0] = x
    h = x
    for step in range(steps):
        with np.errstate(over="ignore", invalid="ignore"):
            z = h @ w.T
        _finite_computation(z, "preactivation")
        h, derivative = _phi0(z)
        values = None
        if adaptive or (keep and diagnostic_basis):
            values, basis_derivative = _basis(z)
        if adaptive:
            # Broadcasting shares A1's single row over neurons.  Do not skip
            # zero coefficients: BPTT still needs basis values to learn them.
            with np.errstate(over="ignore", invalid="ignore"):
                h = h + np.sum(values * c[None, :, :], axis=-1)
                derivative = derivative + np.sum(basis_derivative * c[None, :, :], axis=-1)
            _finite_computation(h, "activation")
            _finite_computation(derivative, "activation derivative")
        outputs[:, step] = (h[:, READ[0]] - h[:, READ[1]]) / SQRT2
        if keep:
            cache["states"][step + 1] = h
            cache["preactivations"][step] = z
            cache["activation_derivatives"][step] = derivative
            if cache["basis"] is not None:
                cache["basis"][step] = values
    _finite_computation(outputs, "readout")
    return (outputs, cache) if keep else outputs


def forward(x, w, c, steps, kind, return_cache=False):
    """One-shot input, synchronous recurrent updates, and fixed scalar readout.

    Parameters: x[batch,N], w[N,N], N>=14; positive integer steps; kind in
    A0/A1/A2/A3/A4.  c is (0,8) for A0/A4, (1,8) for A1, (N,8) for A2/A3.
    All real numeric inputs are converted to FP64; inputs are not mutated.

    Return outputs[batch,steps].  With return_cache=True, return (outputs,
    cache), where cache is a dict with ``states`` [steps+1,batch,N] including
    the initial input, ``preactivations`` [steps,batch,N], ``basis``
    [steps,batch,N,8], and ``activation_derivatives`` [steps,batch,N].
    The final field includes the correction's chain derivative.  The
    basis is exposed even for A0/A4 when a diagnostic cache is requested;
    this additional evaluation costs work.  Uncached A0/A4 forwards and
    A0/A4 loss_grad calls skip that unused spline computation.
    """
    x, w, c, steps = _inputs(x, w, c, steps, kind)
    return _rollout(x, w, c, steps, kind, bool(return_cache), diagnostic_basis=bool(return_cache))


def _teachers(y, times, invvar, batch, steps):
    raw_times = np.asarray(times)
    if raw_times.ndim != 1 or not np.issubdtype(raw_times.dtype, np.integer):
        raise ValueError("times must be a one-dimensional integer array")
    if np.issubdtype(raw_times.dtype, np.unsignedinteger) and np.any(
        raw_times > np.iinfo(np.int64).max
    ):
        raise ValueError("times are outside the supported integer range")
    times = np.asarray(raw_times, dtype=np.int64)
    y, invvar = _real64(y, "y"), _real64(invvar, "invvar")
    if y.shape != (batch, len(times)) or invvar.shape != times.shape or np.any(invvar <= 0):
        raise ValueError("inconsistent targets, times or normalization")
    use = np.flatnonzero(times >= 0)
    active_times = times[use]
    if (len(use) == 0 or np.any(times < -1) or np.any(active_times >= steps)
            or len(np.unique(active_times)) != len(active_times)):
        raise ValueError("active times must be distinct and in range; -1 disables a teacher")
    return y, times, invvar, use, active_times


def loss_grad(x, y, w, c, steps, times, invvar, kind, compute_grad_c=True):
    """Return (mean active NMSE, grad_w, grad_c) using exact BPTT.

    y has shape (batch,len(times)); invvar has shape (len(times),) and
    contains positive finite inverse variances supplied from training data.
    A nonnegative times[k] is a zero-based output column.  A time of -1
    disables that teacher.  Active times must be distinct and < steps.
    The loss averages weighted squared residuals over the batch and the
    active teachers only.  There is no additional average over neurons.

    grad_c has c's shape.  A1 sums the coefficient adjoint over both batch
    and neurons; A2/A3 sum over batch.  By default A3 returns its mathematical
    grad_c for checking.  Set compute_grad_c=False during frozen-A3 training
    to skip coefficient-gradient contractions and return zero grad_c.  This
    does not skip the activation's chain derivative or change grad_w.
    The optimizer MUST exclude A3 coefficients from updates, gradient
    clipping, and Adam state.  A0/A4 return shape (0,8).
    Clipping, Adam, initialization, data variance estimation, and task/run
    scheduling are the caller's responsibilities.
    """
    x, w, c, steps = _inputs(x, w, c, steps, kind)
    y, _, invvar, use, active_times = _teachers(y, times, invvar, len(x), steps)
    prediction, cache = _rollout(x, w, c, steps, kind, keep=True)
    with np.errstate(over="ignore", invalid="ignore"):
        residual = prediction[:, active_times] - y[:, use]
        loss = float(np.mean(residual**2 * invvar[use]))
        direct = np.zeros_like(prediction)
        direct[:, active_times] = (
            2.0 * residual * invvar[use] / (len(x) * len(use) * SQRT2)
        )
    _finite_computation(loss, "loss")
    _finite_computation(direct, "readout adjoint")
    grad_w, grad_c = np.zeros_like(w), np.zeros_like(c)
    adjoint = np.zeros_like(x)
    with np.errstate(over="ignore", invalid="ignore"):
        for step in range(steps - 1, -1, -1):
            adjoint[:, READ[0]] += direct[:, step]
            adjoint[:, READ[1]] -= direct[:, step]
            if compute_grad_c and kind == "A1":
                grad_c[0] += np.einsum("bn,bnk->k", adjoint, cache["basis"][step])
            elif compute_grad_c and kind in ("A2", "A3"):
                grad_c += np.einsum("bn,bnk->nk", adjoint, cache["basis"][step])
            dz = adjoint * cache["activation_derivatives"][step]
            grad_w += dz.T @ cache["states"][step]
            adjoint = dz @ w
    _finite_computation(grad_w, "weight gradient")
    _finite_computation(grad_c, "coefficient gradient")
    return loss, grad_w, grad_c


__all__ = [
    "READ", "SQRT2", "N_BASIS", "KINDS", "SPACING", "RAW_CENTERS",
    "BASIS_INDICES", "ANCHOR_WEIGHTS", "phi0", "basis", "forward", "loss_grad",
]
