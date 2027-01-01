"""Paired synthetic ARC / MLP trials. Run from the repository root."""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from arc.core import AdamState, READ, SQRT2, adam_update, loss_grad, rollout
from .relu_control import row_metrics

TASKS = ("direct", "mean", "spread")
ARMS = ("base", "equalize", "sham")
TRIALS = 30
WIDTH = 16
STEPS = 3
RATE = 0.001


def target(x, task):
    if task == "direct":
        return x[:, 0] / 4
    if task == "mean":
        return x.mean(axis=1)
    if task == "spread":
        return 4 * x.var(axis=1)
    raise ValueError(task)


def dataset(seed):
    # Streams do not depend on model, task, or intervention.
    rng = np.random.default_rng([seed, 1])
    train = rng.uniform(-0.5, 0.5, (10000, WIDTH)).astype(np.float32)
    batches = np.stack([rng.permutation(len(train)) for _ in range(8)]).reshape(-1, 100)
    rng = np.random.default_rng([seed, 2])
    x = rng.uniform(-0.5, 0.5, (2000, WIDTH)).astype(np.float32)
    order = rng.permuted(np.broadcast_to(np.arange(WIDTH), x.shape), axis=1)
    shifted = x + rng.choice([-0.25, 0.25], size=(len(x), 1)).astype(np.float32)
    # Same row mean, one quarter of the original variance.
    narrow = (x + x.mean(axis=1, keepdims=True)) / 2
    return train, batches, (x, order, shifted, narrow)


def intervene(w, arm, rng, rate=RATE):
    """Equalize and sham preserve norms. The two projection controls drop one axis."""
    if arm == "base":
        return w
    if arm in ("block_mean", "block_contrast"):
        # Orthogonal projection after the update. No preprocessing at inference.
        axis = np.ones(w.shape[1], dtype=w.dtype)
        if arm == "block_contrast":
            axis[1::2] = -1
        return w - (w @ axis)[:, None] * axis[None, :] / len(axis)
    norm = np.linalg.norm(w, axis=1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError("undefined direction for a zero row")
    u = w / norm
    goal = np.copysign(np.full_like(u, 1 / np.sqrt(w.shape[1])), u)
    projection = (goal*u).sum(axis=1, keepdims=True)
    tangent = goal - projection*u
    if arm == "sham":
        noise = rng.standard_normal(u.shape, dtype=u.dtype)
        noise -= (noise*u).sum(axis=1, keepdims=True)*u
        length = np.linalg.norm(noise, axis=1, keepdims=True)
        if np.any(length == 0):
            raise ValueError("degenerate sham direction")
        tangent = noise / length * np.linalg.norm(tangent, axis=1, keepdims=True)
    elif arm != "equalize":
        raise ValueError(arm)
    direction = (1-rate+rate*projection)*u + rate*tangent
    return norm * direction / np.linalg.norm(direction, axis=1, keepdims=True)


def initial_matrix(seed):
    rng = np.random.default_rng([seed, 3])
    q, r = np.linalg.qr(rng.normal(size=(WIDTH, WIDTH)))
    return (q * np.where(np.diag(r) < 0, -1, 1)).astype(np.float32)


def fit_arc(train, y, batches, seed, arm):
    w = initial_matrix(seed)
    opt = AdamState.zeros(w)
    noise = np.random.default_rng([seed, 4])
    times = np.array([STEPS-1])
    for ids in batches:
        _, grad = loss_grad(train[ids], y[ids, None], w, STEPS, times, np.ones(1))
        w, opt = adam_update(w, opt, grad, lr=0.003, clip=1.0)
        w = intervene(w, arm, noise)
    return w


def arc_jacobian(w, x, steps=STEPS):
    """Derivative of the last scalar readout with respect to each input."""
    _, _, ds = rollout(x, w, steps, keep=True)
    adj = np.zeros_like(x)
    adj[:, READ] = [1/SQRT2, -1/SQRT2]
    for d in reversed(ds):
        adj = (adj*d) @ w
    return adj


def row_entropy(grad):
    mass = np.abs(grad.astype(float))
    total = mass.sum(1, keepdims=True)
    p = mass / np.where(total == 0, 1, total)
    return -(p * np.log(p, where=p > 0, out=np.zeros_like(p))).sum(1) / np.log(p.shape[1])


def score(y, prediction):
    y = y.astype(float)
    return 1 - np.mean((prediction-y)**2)/np.var(y)


def evaluate(data, task, predict, jacobian):
    x, order, shifted, narrow = data
    permuted = np.take_along_axis(x, order, axis=1)
    y = target(x, task)
    pred, perm, ood, thin = np.split(
        predict(np.vstack([x, permuted, shifted, narrow])).astype(float), 4)
    grad, other = np.split(jacobian(np.vstack([x, permuted])).astype(float), 2)
    expected = np.take_along_axis(grad, order, axis=1)
    power = np.sum(grad**2)
    if power == 0:
        raise ValueError("zero total input sensitivity")
    return dict(iid=score(y, pred), ood=score(target(shifted, task), ood),
                perm_mse=np.mean((perm-pred)**2) / np.var(y.astype(float)),
                pair_mse=np.mean(((pred-thin)-(y-target(narrow, task)))**2) / np.var(y.astype(float)),
                grad_entropy=row_entropy(grad).mean(),
                grad_mse=np.sum((expected-other)**2)/power)


def metrics(matrices):
    out = {}
    for i, w in enumerate(matrices, start=1):
        for key, v in zip(("entropy", "gini", "cosine"), row_metrics(w.astype(float))):
            out[f"{key}{i}"] = v
    return out


def trial(job):
    seed, task, arm = job
    train, batches, data = dataset(seed)
    y = target(train, task)
    if arm == "mlp":
        from . import mlp
        params = mlp.fit(train, y, batches, seed)
        result = evaluate(data, task, lambda x: mlp.predict(params, x),
                          lambda x: mlp.jacobian(params, x))
        geometry = metrics(mlp.matrices(params))
    else:
        w = fit_arc(train, y, batches, seed, arm)
        result = evaluate(data, task, lambda x: rollout(x, w, STEPS)[:, -1],
                          lambda x: arc_jacobian(w, x))
        geometry = metrics([w])
        # Same trained matrix. Earlier times are diagnostic and never supervised.
        for t in range(1, STEPS):
            early = evaluate(data, task, lambda x: rollout(x, w, t)[:, -1],
                             lambda x: arc_jacobian(w, x, t))
            for k in ("iid", "perm_mse", "grad_entropy", "grad_mse"):
                result[f"{k}_t{t}"] = early[k]
    return dict(seed=seed, task=task, arm=arm, **geometry, **result)


def jobs_for(model):
    if model == "followup":
        for seed in range(TRIALS, 2*TRIALS):
            for task in TASKS:
                arms = ARMS if task == "spread" else ("base",)
                for arm in (*arms, "block_mean", "block_contrast"):
                    yield seed, task, arm
        return
    arms = ARMS if model == "arc" else ("mlp",)
    for seed in range(TRIALS):
        for task in TASKS:
            for arm in arms:
                yield seed, task, arm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("arc", "mlp", "followup"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = list(jobs_for(args.model))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(trial, jobs)):
            if i == 0:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
