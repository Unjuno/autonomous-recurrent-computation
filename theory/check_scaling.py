"""FP64 check of the first-order coefficient construction, not a training run."""
import numpy as np


def construct(n, d, rng):
    r = np.zeros(n)
    r[12], r[13] = 1/np.sqrt(2), -1/np.sqrt(2)
    # Complete r to an orthonormal row basis using a signed 2x2 block.
    basis = np.eye(n)
    basis[12] = r
    basis[13, 12] = basis[13, 13] = 1/np.sqrt(2)
    basis[[0, 12]] = basis[[12, 0]]
    inp = [i for i in range(n) if i not in (12, 13)][:d]
    E = np.eye(n)[:, inp]
    V0 = np.vstack((basis, basis[0]))
    desired = V0[1:] @ E + rng.normal(0, .01/np.sqrt(n), (n, d))
    V = V0.copy()
    V[1:] += (desired - V0[1:] @ E) @ E.T
    W = np.linalg.solve(V[:-1], V[1:])
    row = r.copy()
    actual = []
    for _ in range(n):
        row = row @ W
        actual.append(row @ E)
    return float(np.max(np.abs(np.asarray(actual)-desired))), float(np.linalg.cond(V[:-1]))


if __name__ == '__main__':
    rng = np.random.default_rng(20261215)
    print('N,d,T,max_abs_error,cond_V')
    for n in (14, 28, 56, 112, 224):
        e, k = construct(n, n-2, rng)
        print(f'{n},{n-2},{n},{e:.17g},{k:.17g}')
        assert e < 1e-10
