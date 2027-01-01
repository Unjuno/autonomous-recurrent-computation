"""NumPy FP32 baseline. Incoming weights are rows and biases are separate."""
import numpy as np


def _init(seed):
    rng = np.random.default_rng(seed)

    def normal(shape, variance):
        return rng.standard_normal(shape, dtype=np.float32) * np.float32(np.sqrt(variance))

    return (normal((64, 16), 2/16), np.zeros(64, np.float32),
            normal((64, 64), 2/64), np.zeros(64, np.float32),
            normal(64, 1/64), np.zeros(1, np.float32))


def matrices(params):
    return params[0], params[2]


def _forward(params, x):
    w1, b1, w2, b2, w3, b3 = params
    h1 = np.maximum(x @ w1.T + b1, 0)
    h2 = np.maximum(h1 @ w2.T + b2, 0)
    return h1, h2, h2 @ w3 + b3


def predict(params, x):
    return _forward(params, x)[2]


def jacobian(params, x):
    """One input gradient per example. Take the ReLU derivative at zero as zero."""
    h1, h2, _ = _forward(params, x)
    w1, w2 = matrices(params)
    return ((((h2 > 0) * params[4]) @ w2) * (h1 > 0)) @ w1


def _gradients(params, x, y):
    h1, h2, pred = _forward(params, x)
    d3 = (pred - y) * (2 / len(x))
    d2 = (d3[:, None] * params[4]) * (h2 > 0)
    d1 = (d2 @ params[2]) * (h1 > 0)
    return (d1.T @ x, d1.sum(0), d2.T @ h1, d2.sum(0),
            d3 @ h2, d3.sum(keepdims=True))


def fit(x, y, batches, seed):
    """MSE, He-normal hidden layers, zero biases, Adam in the given batch order."""
    x, y = np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 16 or y.shape != (len(x),):
        raise ValueError("expected x[N,16] and y[N]")
    params = _init(seed)
    moments = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    for t, ix in enumerate(batches, start=1):
        grads = _gradients(params, x[ix], y[ix])
        scale = 0.003 / (1 - 0.9**t)
        correction = 1 - 0.999**t
        for p, g, (m, v) in zip(params, grads, moments):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g**2
            p -= scale * m / (np.sqrt(v / correction) + 1e-8)
    return params
