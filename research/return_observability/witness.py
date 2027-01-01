"""A two-delay analytic witness for arc.core.rollout. No intervention in inference."""
import numpy as np
from arc.core import READ, SQRT2


def encode(a, b, p, dtype=np.float64):
    """One raw input per row. p=0 is a deliberate non-identifiability control."""
    rows = np.column_stack([v.ravel() for v in np.broadcast_arrays(a, b, p)])
    if not np.isfinite(rows).all() or (np.abs(rows[:, :2]) > 1).any():
        raise ValueError("finite |a|, |b| <= 1 required")
    if ((rows[:, 2] < 0) | (rows[:, 2] > 0.5)).any():
        raise ValueError("0 <= p <= 0.5 required")
    x = np.zeros((len(rows), 14), dtype=dtype)
    x[:, [0, 10, 1]] = rows
    return x


def retention(feedback):
    if not 0 <= feedback <= 1:
        raise ValueError("feedback must lie in [0,1]")
    return 1 - feedback


def weights(dtype=np.float64, *, feedback=0.0):
    """Compile once. All rows, including the two latency paths, run on every step."""
    e = np.eye(14, dtype=dtype)
    w = np.zeros_like(e)
    a = e[0] + e[2] - e[3]
    b = e[10] - e[11]
    q = e[1] + (e[READ[0]] - e[READ[1]]) / SQRT2
    # At zero feedback this is a quarter turn. Only two rows change with gain.
    w[2] = retention(feedback) * b / 2 + feedback * q
    w[10] = -a / 2
    w[4], w[6] = (a + q) / 4, (a - q) / 4
    # Linear forms on the previous four features. No runtime routing operation.
    previous = e[4] - e[5] - e[6] + e[7]
    product = 4 * (e[4] + e[5] - e[6] - e[7])
    fast, slow = (previous + product) / 2, (previous - product) / 2
    w[8] = slow / 2
    w[READ[0]] = (fast + e[8] - e[9]) / SQRT2
    w[3::2] = -w[2::2]
    return w


def reference(a, b, p, steps, *, feedback=0.0):
    """Independent scalar flow, for target generation and testing only."""
    a, b, q = (v.astype(float) for v in np.broadcast_arrays(a, b, p))
    fast = slow = wait = np.zeros_like(q)
    r = retention(feedback)
    out = []
    for _ in range(steps):
        next_a = r*b + 2*feedback*q
        fast, slow, wait, q = (1+a)*q/2, (1-a)*q/2, slow, fast+wait
        out.append(q)
        a, b = next_a, -a
    return np.stack(out, axis=-1)


def decode(outputs, floor=1e-5, *, feedback=0.0):
    """Offline diagnostic using times 2,3,5,7 only. Rows with weak mass give NaN.

    The default floor also rejects residuals from a zero payload in the FP32
    grid test. The dtype of outputs alone need not match the state precision.
    The function is an inverse on the witness manifold, not a validity certificate
    for arbitrary signals. No clipping of out-of-range predictions.
    """
    y = np.asarray(outputs, dtype=float)
    if y.ndim != 2 or y.shape[1] < 7 or floor <= 0 or not np.isfinite(floor):
        raise ValueError("need [batch, >=7] and finite positive floor")
    q2, q3, q5, q7 = y[:, [1, 2, 4, 6]].T
    p = q2 + q3
    r = retention(feedback)
    denom = r**2*q3 + r**3*q5
    ok = (p > floor) & (denom > floor) & np.isfinite(y[:, [1, 2, 4, 6]]).all(axis=1)
    a = 2*np.divide(q2, p, where=ok, out=np.full_like(p, np.nan)) - 1
    c2 = (1 - r*a)/2
    q4 = c2*q2
    # c30 and c50 are branch fractions evaluated at b=0.
    c30 = 0.5 + feedback*(q2 - r*p)
    c4 = (1 + r**2*a)/2 + feedback*q3
    c50 = 0.5 + feedback*(r**2*p - r*q2 + q4)
    residual = (1-c2)*q2 + c30*q3 - q5 + q7 - (1-c4)*q4 - c50*q5
    b = np.divide(2*residual, denom, where=ok, out=np.full_like(p, np.nan))
    return np.column_stack([a, b, np.where(ok, p, np.nan)])
