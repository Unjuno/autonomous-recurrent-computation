"""A ReLU parameterization control, independent of ARC training."""
import numpy as np


def row_metrics(w):
    """Mean normalized entropy, ordinary Gini and signed off-diagonal cosine."""
    mass = np.sum(np.abs(w), axis=1, keepdims=True)
    if min(w.shape) < 2 or np.any(mass == 0):
        raise ValueError("both dimensions must be >= 2 and every row nonzero")
    p = np.abs(w) / mass
    n = w.shape[1]
    entropy = -(p * np.log(p, where=p > 0, out=np.zeros_like(p))).sum(1) / np.log(n)
    gini = np.sort(p, axis=1) @ (2*np.arange(n) + 1 - n) / n
    unit = w / np.linalg.norm(w, axis=1, keepdims=True)
    cosine = (unit @ unit.T)[np.triu_indices(len(w), k=1)]
    return np.array([entropy.mean(), gini.mean(), cosine.mean()])


def forward(x, w1, b1, w2, b2, w3, b3):
    """Scalar per example and its input gradient. Use derivative zero at a kink."""
    h1 = np.maximum(x @ w1.T + b1, 0)
    h2 = np.maximum(h1 @ w2.T + b2, 0)
    grad1 = ((h2 > 0) * w3) @ w2
    return h2 @ w3 + b3, (grad1 * (h1 > 0)) @ w1


def run():
    """Seed 0, untrained FP64 MLP. Scale the first hidden unit by 1/64."""
    rng = np.random.default_rng(0)
    w1, b1 = rng.normal(size=(64, 16))/4, rng.normal(size=64)
    w2, b2 = rng.normal(size=(64, 64))/8, rng.normal(size=64)
    w3, b3 = rng.normal(size=64)/8, rng.normal()
    x = rng.normal(size=(2000, 16))
    scale = np.ones(64)
    scale[0] = 1/64
    # ReLU(s*z) = s*ReLU(z) for s > 0. Cancel s in the next column.
    u1, c1, u2 = w1 * scale[:, None], b1 * scale, w2 / scale
    y, dy = forward(x, w1, b1, w2, b2, w3, b3)
    z, dz = forward(x, u1, c1, u2, b2, w3, b3)
    errors = np.array([np.max(np.abs(y-z)), np.max(np.abs(dy-dz))])
    before = np.stack([row_metrics(w1), row_metrics(w2)])
    after = np.stack([row_metrics(u1), row_metrics(u2)])
    return errors, before, after


if __name__ == "__main__":
    errors, before, after = run()
    print("Max absolute errors (output, input gradient)", errors)
    print("Hidden layers (entropy, Gini, signed cosine)")
    print("Before", before, "After", after, sep="\n")
