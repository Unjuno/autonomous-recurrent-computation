"""Paired output-only training. See README.md for measurement definitions."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from arc.core import AdamState, adam_update, loss_grad, rollout
from .witness import encode, reference

MASKS = ("2346", "2356", "2347", "2357", "rotate7", "anchor7",
         "dense7", "dense14", "dense28", "short_first", "long_first", "alternate")
# Replicate only the comparisons specified before running seeds 8..15.
REPLICATION = ("2357", "anchor7", "short_first", "long_first",
               "alternate", "dense7", "dense28")
STEP_BUDGET = 7 * 2500
BATCH = 64


def sample(rng, n, steps, feedback):
    a, b = rng.uniform(-1, 1, (2, n))
    a[:n // 2] = 1  # Exact ambiguity up to time 6 for half the inputs.
    p = rng.uniform(0.125, 0.5, n)
    return encode(a, b, p), reference(a, b, p, steps, feedback=feedback)


def schedule(mask):
    """One (horizon, zero-based teacher times) pair for each Adam update."""
    if mask in ("short_first", "long_first", "alternate"):
        short, long = (7, np.arange(7)), (28, np.arange(28))
        pairs = STEP_BUDGET // 35
        if mask == "alternate":
            return [short, long] * pairs
        blocks = [short] * pairs + [long] * pairs
        return blocks if mask == "short_first" else blocks[::-1]
    steps = 7
    if mask.startswith("dense"):
        steps = int(mask[5:])
        cycle = np.arange(steps)[None, :]
    elif mask == "rotate7":
        cycle = np.arange(28).reshape(7, 4) % 7
    elif mask == "anchor7":
        cycle = np.column_stack((np.arange(6).reshape(2, 3), [6, 6]))
    else:
        cycle = (np.array(list(mask), dtype=int) - 1)[None, :]
    return [(steps, cycle[i % len(cycle)]) for i in range(STEP_BUDGET // steps)]


def fit(seed, mask, feedback):
    # The data, orthogonal initial matrix and batch stream are paired by seed.
    rng = np.random.default_rng(seed)
    plan = schedule(mask)
    x, y = sample(rng, 1024, max(t for t, _ in plan), feedback)
    q, r = np.linalg.qr(rng.normal(size=(14, 14)))
    w = q * np.where(np.diag(r) >= 0, 1.0, -1.0)
    opt = AdamState.zeros(w)
    for steps, times in plan:
        ix = rng.integers(len(x), size=BATCH)
        target = y[np.ix_(ix, times)]
        _, grad = loss_grad(x[ix], target, w, steps, times, np.ones(len(times)))
        w, opt = adam_update(w, opt, grad, lr=0.003, clip=1.0)
    return w


def relative_error(pred, truth):
    return np.sum((pred - truth)**2) / np.sum(truth**2)


def evaluate(w, test_seed=10001, feedback=0.0):
    x, y = sample(np.random.default_rng(test_seed), 2048, 56, feedback)
    pred = rollout(x, w, 56)
    # Counterfactual pairs at fixed mass and a=1. Their first six targets agree.
    p = np.linspace(0.125, 0.5, 128)
    pair = encode(1, np.array([[-1], [1]]), p)
    lo, hi = np.split(rollout(pair, w, 7), 2)
    r = 1 - feedback
    gap = r**3 * (1+r) * p / 2
    return {
        "prefix": relative_error(pred[:, :7], y[:, :7]),
        "t8_21": relative_error(pred[:, 7:21], y[:, 7:21]),
        "interior_t8_21": relative_error(pred[1024:, 7:21], y[1024:, 7:21]),
        "t29_56": relative_error(pred[:, 28:], y[:, 28:]),
        "leak": np.sum((hi[:, :6] - lo[:, :6])**2) / np.sum(p**2),
        "contrast": relative_error(hi[:, 6] - lo[:, 6], gap),
    }


def run(job):
    seed, mask, feedback = job
    w = fit(seed, mask, feedback)
    metrics = evaluate(w, 10001 if seed < 8 else 20002, feedback)
    return {"seed": seed, "mask": mask, "feedback": feedback, **metrics}


def main():
    jobs = [(seed, mask, 0.0) for seed in range(8) for mask in MASKS]
    jobs += [(seed, mask, g) for g in (0.0, 0.5)
             for seed in range(8, 16) for mask in REPLICATION]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, row in enumerate(pool.map(run, jobs)):
            if i == 0:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
