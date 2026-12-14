"""Reward selection is external to the network; no new trainable modules."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment
from .core import rollout, loss_grad, adam_update


def cost_matrix(pred, y, inverse_variance):
    """Batch-common teacher-by-time normalized squared error (K,T)."""
    pred, y, iv = np.asarray(pred), np.asarray(y), np.asarray(inverse_variance)
    return np.mean((pred[:, None, :] - y[:, :, None])**2, axis=0) * iv[:, None]


def assign(cost):
    """Minimum-sum injective assignment; not a minimum-max solver."""
    k, t = cost.shape
    if k < 1 or k > t:
        raise ValueError("need 1 <= number of teachers <= number of times")
    rows, cols = linear_sum_assignment(cost)
    if not np.array_equal(rows, np.arange(k)) or not np.isfinite(cost[rows, cols]).all():
        raise ValueError("no feasible assignment")
    return cols


def score(cost, times=None):
    times = assign(cost) if times is None else np.asarray(times, dtype=int)
    err = cost[np.arange(len(times)), times]
    return float(err.mean() + err.max()), times, err


def v2_plans(cost, horizon):
    """Readable version of the three-candidate v2 policy.

    Each returned candidate is a list of horizon reward assignments.
    A worst-teacher-only prefix is followed by the joint assignment.
    For a uniquely feasible assignment the forbidden-time candidate is omitted.
    """
    if horizon < 1:
        raise ValueError("positive horizon required")
    _, a, err = score(cost)
    k = int(np.argmax(err))
    plans = [[a.copy() for _ in range(horizon)]]
    alt = cost.copy()
    alt[k, a[k]] = np.inf
    try:
        b = assign(alt)
        plans.append([b.copy() for _ in range(horizon)])
    except ValueError:
        pass
    only = np.full(len(a), -1, dtype=int)
    only[k] = a[k]
    plans.append([only.copy() if j < horizon // 2 else a.copy() for j in range(horizon)])
    return plans


@dataclass(frozen=True)
class Selection:
    weights: np.ndarray
    adam: object
    candidate: int
    scores: tuple
    attempted_updates: int
    accepted_updates: int
    probe_evaluations: int


def select_plan(w, state, train_batches, probe, steps, inverse_variance, plans, lr=1e-3):
    """Evaluate equal-length candidate plans on an independent probe batch.

    All plans start from the same weights, Adam state and training batches.
    Only the chosen updated state is returned; probe targets never enter rollout.
    Candidate evaluation uses minimum-sum assignment followed by mean + max NMSE.
    The caller must use separate calibration and final-test data.
    """
    if not plans or not train_batches or any(len(p) != len(train_batches) for p in plans):
        raise ValueError("nonempty, equal-length plans and training batches required")
    px, py = probe
    candidates, scores = [], []
    for plan in plans:
        ww, ss = w.copy(), state
        for (x, y), times in zip(train_batches, plan):
            _, g = loss_grad(x, y, ww, steps, times, inverse_variance)
            ww, ss = adam_update(ww, ss, g, lr=lr)
        q, _, _ = score(cost_matrix(rollout(px, ww, steps), py, inverse_variance))
        candidates.append((ww, ss))
        scores.append(q)
    chosen = int(np.argmin(scores))
    ww, ss = candidates[chosen]
    return Selection(ww, ss, chosen, tuple(scores), len(plans) * len(train_batches), len(train_batches), len(plans))
