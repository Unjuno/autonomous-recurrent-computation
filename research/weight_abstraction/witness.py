"""Two shared ARC matrices with equal magnitudes and row Gram matrices."""
import numpy as np

from arc.core import READ


PAIRS = np.delete(np.arange(34), READ).reshape(16, 2)
INPUT = PAIRS.ravel()[2:18]  # Pair zero is empty only at initialization.


def encode(x):
    """Place a batch of raw inputs in the initial state without centering."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 16 or not (np.abs(x) <= 0.5).all():
        raise ValueError("expected x[batch, 16] in [-0.5, 0.5]")
    h = np.zeros((len(x), 34))
    h[:, INPUT] = x
    return h


def weights(*, flipped=False):
    """Scale the sum of squared deviations at tick two, optionally negating term 0."""
    w = np.zeros((34, 34))
    center = (np.eye(16) - 1 / 16) / 2
    w[np.ix_(PAIRS[:, 0], INPUT)] = center
    w[np.ix_(PAIRS[:, 1], INPUT)] = -center
    w[READ[0], PAIRS.ravel()] = 1 / 32
    w[READ[1]] = -w[READ[0]]
    if flipped:
        w[:, PAIRS[0]] *= -1
    return w
