"""Exploratory comparison of centering once vs at every step, spread task."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from arc.core import AdamState, adam_update, loss_grad, rollout
from .experiment import (STEPS, TRIALS, arc_jacobian, dataset, evaluate,
                         initial_matrix, target)


def center(x):
    return x - x.mean(axis=1, keepdims=True)


def objective(x, y, w, repeated):
    # C is the symmetric centering projection. Reusing W C on every step
    # gives dL/dW = (dL/d(W C)) C. For one step of centering only x changes.
    loss, grad = loss_grad(x if repeated else center(x), y[:, None],
                           center(w) if repeated else w, STEPS, [STEPS-1], [1.])
    return loss, center(grad) if repeated else grad


def fit(seed, repeated):
    train, batches, data = dataset(seed)
    y = target(train, "spread")
    w = initial_matrix(seed)
    opt = AdamState.zeros(w)
    for ids in batches:
        _, grad = objective(train[ids], y[ids], w, repeated)
        w, opt = adam_update(w, opt, grad, lr=0.003, clip=1.0)
    return (center(w) if repeated else w), data


def trial(job):
    seed, repeated = job
    w, data = fit(seed, repeated)

    def predict(x):
        return rollout(x if repeated else center(x), w, STEPS)[:, -1]

    def jacobian(x):
        return arc_jacobian(w, x) if repeated else center(arc_jacobian(w, center(x)))

    result = evaluate(data, "spread", predict, jacobian)
    return dict(seed=seed, arm="every" if repeated else "once", **result)


def main():
    jobs = [(s, repeat) for s in range(TRIALS, 3*TRIALS) for repeat in (False, True)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, row in enumerate(pool.map(trial, jobs)):
            if i == 0:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
