"""Output-only, local identification test for ARC with d = N - 2.

Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python recovery.py > recovery.csv

FP64 test, no training. Native h0 fills all coordinates except 12 and 13.
The oracle supplies only first derivatives at t=0..N+1 and univariate Taylor
coefficients at t=1,2. No hidden activations or weights enter recover().
It returns a unique candidate when the indicated ranks and checks hold.
MATCH means agreement on measured jets, never proof of equality to an
unknown teacher on the entire input domain. Rank failure means UNRESOLVED.
Ground-truth W and independent finite inputs are used only in the audit.
All values and rank thresholds are dimensionless.
"""

import csv
import sys

import numpy as np


RHO = np.array([1.0, -1.0]) / np.sqrt(2.0)
AVG = np.ones(2) / 2
RCOND = 1e-11
TOL = 1e-7


class Unresolved(Exception):
    """A sufficient rank or nonzero condition was not verified."""


class Mismatch(Exception):
    """A measured consistency check exceeded the numerical tolerance."""


def native_order(n):
    """Column permutation mapping native arrays to input-then-port order."""
    return np.r_[0:12, 14:n, 12:14]


def directions(m2):
    """Choose a basis and its pairwise sums avoiding the zero set of m2."""
    d = len(m2)
    basis = np.eye(d)
    basis[np.argmax(abs(m2))] += 2
    i, j = np.triu_indices(d, 1)
    return np.column_stack((basis, basis[:, i] + basis[:, j]))


def measure(w):
    """Native forward Taylor oracle. The ray is x = epsilon * direction.

    At zero phi(z) = z + z^2/2. Coefficients are ordinary polynomial
    coefficients, not unscaled high derivatives. No finite differences.
    """
    n = len(w)
    read = np.zeros(n)
    read[12:14] = RHO
    embedding = np.eye(n)[:, native_order(n)[:-2]]
    h = embedding.copy()
    m = [read @ h]
    for _ in range(n + 1):
        h = w @ h
        m.append(read @ h)
    x = directions(m[2])
    h = np.zeros((5, n, x.shape[1]))
    h[1] = embedding @ x
    jets = []
    for _ in range(2):
        z = w @ h
        h = z.copy()
        for k in range(2, 5):
            for j in range(1, k):
                h[k] += 0.5 * z[j] * z[k - j]
        jets.append(read @ h)
    return np.asarray(m), np.asarray(jets)


def quad(values, x):
    """Invert polarization at x = [basis, pairwise sums] for one quadratic."""
    d = len(x)
    i, j = np.triu_indices(d, 1)
    h = np.diag(values[:d])
    h[i, j] = h[j, i] = (values[d:] - values[i] - values[j]) / 2
    inv = np.linalg.inv(x[:, :d])
    return inv.T @ h @ inv


def check_rank(z, expected, name, stats, cutoff=RCOND):
    singular = np.linalg.svd(z, compute_uv=False)
    rank = int((singular > cutoff * singular[0]).sum())
    stats['rank_' + name] = rank
    if rank < expected:
        raise Unresolved(name)
    stats['cond_' + name] = singular[0] / singular[expected - 1]


def check(a, b, label, stats):
    error = float(np.max(abs(a - b)) / max(1.0, np.max(abs(b))))
    stats['max_residual'] = max(error, stats.get('max_residual', 0.0))
    if not np.isfinite(error) or error > TOL:
        raise Mismatch(label)


def recover(m, jets, stats):
    """Use m and orders 2 / 2,3 to identify; recheck including order 4."""
    d = m.shape[1]
    n = d + 2
    assert m.shape == (n + 2, d)
    x = directions(m[2])
    h0 = np.hstack((m[:n], m[1:n + 1]))
    h1 = np.hstack((m[1:n + 1], m[2:]))
    check_rank(h0, n, 'H', stats)
    row_basis = np.linalg.svd(h0, full_matrices=False)[2]
    check(h1 @ row_basis.T @ row_basis, h1, 'linear_shift', stats)

    # f1=(m1 x)(1+l x). For Q=sym(m1^T l), invert l via Q m1^T.
    if min(np.linalg.norm(m[1]), np.linalg.norm(m[2])) <= RCOND:
        raise Unresolved('linear_term')
    q = quad(jets[0, 2], x)
    p = m[1]
    p2 = p @ p
    ell = 2 * (q @ p) / p2 - p * (p @ q @ p) / p2**2
    check((p @ x) * (ell @ x), jets[0, 2], 'first_quadratic', stats)
    c = np.outer(RHO, p) + ell
    check_rank(c, 2, 'C', stats)
    cp = np.linalg.pinv(c, rcond=RCOND)
    b = h0[:, :d]
    check_rank(b, d, 'B', stats)
    # Use measured blocks B1=A B and B2=A B1 directly instead of
    # constructing A=H1 H0^+ then multiplying by B. The latter amplifies
    # errors on ill-conditioned H0 and may mask rank deficiency in K.
    b1, b2 = h0[:, d:], h1[:, d:]
    p0 = np.linalg.lstsq(b, b1, rcond=RCOND)[0]
    d0 = (b1 - b @ p0) @ cp
    s0 = np.column_stack((b, d0))
    check_rank(s0, n, 'S', stats)
    check(b @ p0 + d0 @ c, b1, 'port_linear', stats)
    check(s0[0], np.r_[np.zeros(d), RHO], 'readout', stats)
    right = np.linalg.solve(s0, (b2 - b1 @ p0) @ cp)
    w0 = np.column_stack((np.vstack((p0, c)), right))
    c2 = (w0 @ w0)[d:, :d]

    # Recover both quadratics in the two preactivation coordinates.
    g = jets[1, 2] - (m[2] @ x) * (AVG @ c2 @ x)
    k = (jets[1, 3] - g * (AVG @ c2 @ x)) / (m[2] @ x)
    q_obs = RHO[:, None] * g + k
    q0 = w0[d:] @ ((w0[:, :d] @ x)**2) / 2
    delta = np.array([quad(row, x) for row in q_obs - q0])
    kernel = np.linalg.svd(c, full_matrices=True)[2][2:]
    design = np.vstack([c * (p0 @ u) for u in kernel])
    rhs = np.vstack([2 * (u @ delta @ cp) for u in kernel])
    # Heuristic roundoff guard for the upstream least-squares solve.
    # This is not a rigorous backward-error bound.
    cutoff = max(RCOND, n * np.finfo(float).eps * stats['cond_B'])
    check_rank(design, d, 'K', stats, cutoff)
    shear = np.linalg.lstsq(design, rhs, rcond=RCOND)[0]
    check(design @ shear, rhs, 'polarization', stats)
    t = np.eye(n)
    t[:d, d:] = shear
    tinv = np.eye(n)
    tinv[:d, d:] = -shear
    w = t @ w0 @ tinv
    order = np.argsort(native_order(n))
    w = w[np.ix_(order, order)]
    m_hat, jets_hat = measure(w)
    check(m_hat, m, 'moments', stats)
    check(jets_hat, jets, 'early_polynomials', stats)
    return w


def forward(w, x):
    """Independent piecewise nonlinear rollout, including outside the center."""
    n = len(w)
    h = np.zeros((n, x.shape[1]))
    h[native_order(n)[:-2]] = x
    outputs = []
    for _ in range(n + 1):
        z = w @ h
        h = z + 0.5 * z**2
        lo, hi = z < -0.5, z > 0.5
        h[lo] = -1 + 0.625 / (1 + 0.8 * (-0.5 - z[lo]))
        h[hi] = 1 - 0.375 / (1 + 4 * (z[hi] - 0.5))
        outputs.append((h[12] - h[13]) / np.sqrt(2))
    return np.asarray(outputs)


def trial(n, seed, mode):
    rng = np.random.default_rng(seed)
    w = np.linalg.qr(rng.standard_normal((n, n)))[0]
    d = n - 2
    order = native_order(n)
    if mode == 'dense':
        w += 0.1 * rng.standard_normal((n, n)) / np.sqrt(n)
    elif mode == 'zero':
        w.fill(0)
    elif mode == 'diagonal_block':
        # With P_true diagonal and invertible, K annihilates diag(P_true)^(-1).
        w[np.ix_(order[:d], order[:d])] = np.diag(np.linspace(-1, 1, d))
    m, jets = measure(w)
    if mode == 'bad_linear':
        m[-1, 0] += 0.1
    elif mode == 'bad_quadratic':
        # Add a homogeneous square that does not vanish on ker(m1).
        u = np.linalg.svd(m[1:2])[2][1]
        jets[0, 2] += 0.1 * (u @ directions(m[2]))**2
    elif mode == 'bad_quartic':
        # Identical identification data, incompatible order-four output.
        jets[1, 4] += 0.1 * directions(m[2])[0]**4
    stats = dict(N=n, seed=seed, mode=mode)
    try:
        w_hat = recover(m, jets, stats)
        x = rng.uniform(-1, 1, (d, 128))
        stats.update(status='MATCH', weight_max=np.max(abs(w_hat - w)),
                     output_max=np.max(abs(forward(w_hat, x) - forward(w, x))))
    except Unresolved as err:
        stats.update(status='UNRESOLVED', reason=str(err))
    except Mismatch as err:
        stats.update(status='MISMATCH', reason=str(err))
    return stats


def main():
    fields = ['N', 'seed', 'mode', 'status', 'reason', 'weight_max',
              'output_max', 'max_residual']
    for name in ('H', 'C', 'B', 'S', 'K'):
        fields.extend(['rank_' + name, 'cond_' + name])
    writer = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    for n in (14, 18, 28):
        for seed in range(8):
            for mode in ('orthogonal', 'dense', 'bad_linear', 'bad_quadratic',
                         'bad_quartic', 'zero', 'diagonal_block'):
                writer.writerow(trial(n, seed, mode))


if __name__ == '__main__':
    main()
