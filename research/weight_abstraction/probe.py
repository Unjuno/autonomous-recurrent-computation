"""Swap only the common component between paired examples, after training."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from arc.core import rollout
from .experiment import STEPS, TRIALS, score, target
from .timing import center, fit


def perturbations(h):
    if len(h) % 2 or h.shape[1] % 2:
        raise ValueError("expected even number of rows and columns")
    mean = h.mean(axis=1, keepdims=True)
    change = np.roll(mean, len(h)//2, axis=0) - mean
    axis = np.ones(h.shape[1], dtype=h.dtype)
    axis[1::2] = -1
    return h+change, h+change*axis, h-change*axis


def probe(seed):
    w, data = fit(seed, False)
    x = data[0]
    y = target(x, "spread")
    out, states, _ = rollout(center(x), w, STEPS, keep=True)
    baseline = score(y, out[:, -1])
    row = dict(seed=seed, iid=baseline)
    for t in (1, 2):
        h = states[t]
        row[f"correlation{t}"] = np.corrcoef(h.mean(axis=1), y)[0, 1]
        swap, plus, minus = [
            baseline - score(y, rollout(v, w, STEPS-t)[:, -1])
            for v in perturbations(h)
        ]
        row[f"swap{t}"] = swap
        row[f"control{t}"] = (plus+minus)/2
    return row


def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, row in enumerate(pool.map(probe, range(2*TRIALS, 3*TRIALS))):
            if i == 0:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
