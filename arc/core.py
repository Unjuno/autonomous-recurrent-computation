"""Readable NumPy reference; zero-based times are used by training helpers."""
from dataclasses import dataclass
import numpy as np

READ = (12, 13)
SQRT2 = np.sqrt(2.0)


def activation(z):
    """Bounded C1 piecewise-quadratic activation and its derivative."""
    z = np.asarray(z, dtype=float)
    h = np.empty_like(z, dtype=float)
    d = np.empty_like(z, dtype=float)
    lo, hi = z < -0.5, z > 0.5
    mid = ~(lo | hi)
    q = 1.0 + 0.8 * (-0.5 - z[lo])
    h[lo], d[lo] = -1.0 + 0.625 / q, 0.5 / q**2
    q = 1.0 + 4.0 * (z[hi] - 0.5)
    h[hi], d[hi] = 1.0 - 0.375 / q, 1.5 / q**2
    h[mid], d[mid] = z[mid] + 0.5 * z[mid]**2, 1.0 + z[mid]
    return h, d


def rollout(x, w, steps, keep=False):
    """One-shot batched input, shared W, synchronous updates, scalar readout.

    x: (B,N), w: (N,N), steps >= 1. Output column 0 is internal time 1.
    With keep=True, return (outputs, states including h0, derivatives).
    """
    x, w = np.asarray(x, dtype=float), np.asarray(w, dtype=float)
    if x.ndim != 2 or w.shape != (x.shape[1], x.shape[1]) or x.shape[1] < 14:
        raise ValueError("expected x[B,N], w[N,N], N>=14")
    if steps < 1:
        raise ValueError("steps must be positive")
    h, hs, ds, out = x, [x], [], []
    for _ in range(steps):
        h, d = activation(h @ w.T)
        out.append((h[:, READ[0]] - h[:, READ[1]]) / SQRT2)
        if keep:
            hs.append(h)
            ds.append(d)
    out = np.stack(out, axis=1)
    return (out, hs, ds) if keep else out


def loss_grad(x, y, w, steps, times, inverse_variance):
    """BPTT of the mean normalized MSE over the active teachers.

    times[k] is a zero-based output column; -1 disables teacher k.
    Active times must be distinct; the assignment is held constant during BPTT.
    """
    times = np.asarray(times, dtype=int)
    iv = np.asarray(inverse_variance, dtype=float)
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    if y.ndim != 2 or y.shape != (len(x), len(times)) or iv.shape != times.shape or np.any(iv <= 0):
        raise ValueError("inconsistent targets, times or normalization")
    use = np.flatnonzero(times >= 0)
    t = times[use]
    if len(use) == 0 or np.any(times < -1) or np.any(t >= steps) or len(np.unique(t)) != len(t):
        raise ValueError("active times must be distinct and in range")
    pred, hs, ds = rollout(x, w, steps, keep=True)
    e = pred[:, t] - y[:, use]
    direct = np.zeros_like(pred)
    direct[:, t] = 2 * e * iv[use] / (len(x) * len(use) * SQRT2)
    g, adj = np.zeros_like(w), np.zeros_like(x, dtype=w.dtype)
    for j in range(steps - 1, -1, -1):
        adj[:, READ[0]] += direct[:, j]
        adj[:, READ[1]] -= direct[:, j]
        dz = adj * ds[j]
        g += dz.T @ hs[j]
        adj = dz @ w
    return float(np.mean(e**2 * iv[use])), g


@dataclass(frozen=True)
class AdamState:
    m: np.ndarray
    v: np.ndarray
    step: int = 0

    @classmethod
    def zeros(cls, w):
        w = np.asarray(w, dtype=float)
        return cls(np.zeros_like(w), np.zeros_like(w), 0)


def adam_update(w, state, gradient, lr=1e-3, clip=1.0):
    """Functional update: neither original weights nor optimizer state is mutated."""
    w = np.asarray(w, dtype=float)
    gradient = np.asarray(gradient, dtype=float)
    norm = float(np.linalg.norm(gradient))
    if not np.isfinite(norm):
        raise FloatingPointError("non-finite gradient")
    g = gradient * min(1.0, clip / max(norm, 1e-12))
    t = state.step + 1
    m = 0.9 * state.m + 0.1 * g
    v = 0.999 * state.v + 0.001 * g**2
    new_w = w - lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    return new_w, AdamState(m, v, t)
