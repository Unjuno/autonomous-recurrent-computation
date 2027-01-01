"""Trajectory diagnostics for four ordered PS-ARC exits. No inference feedback."""
import numpy as np


def _labels(y):
    y = np.asarray(y)
    if (y.ndim != 1 or not y.size or y.dtype.kind not in "iu"
            or np.any(y < 0) or np.any(y >= 16)):
        raise ValueError("expected a nonempty vector of integer labels in [0, 15]")
    return y


def transitions(y, logits):
    """Count transitions for the same examples at each exit. Rates are fractions.

    durable_fix0j starts wrong and stays correct from exit 1 through j.
    retained_fix023 ignores exit 1, allowing a later first repair at exit 2.
    """
    y = _labels(y)
    z = np.asarray(logits, dtype=np.float64)
    if z.shape != (4, len(y), 16) or not np.isfinite(z).all():
        raise ValueError("expected finite logits[4, batch, 16]")
    ok = z.argmax(axis=-1) == y
    z = z - z.max(axis=-1, keepdims=True)
    nll = np.log(np.exp(z).sum(axis=-1)) - z[:, np.arange(len(y)), y]
    result = {"n": len(y)}
    for t in range(4):
        result[f"acc{t}"] = float(ok[t].mean())
        result[f"bits{t}"] = float(nll[t].mean() / np.log(2))
    for i, j in ((0, 1), (1, 2), (2, 3), (0, 2)):
        a, b = ok[i], ok[j]
        cc, wc = int((a & b).sum()), int((~a & b).sum())
        cw, ww = int((a & ~b).sum()), int((~a & ~b).sum())
        pair = dict(cc=cc, wc=wc, cw=cw, ww=ww,
                    repair=wc/(wc+ww) if wc+ww else None,
                    retain=cc/(cc+cw) if cc+cw else None,
                    net=(wc-cw)/len(y))
        result.update({f"{key}{i}{j}": value for key, value in pair.items()})
    for t in (2, 3):
        through = ok[1:t+1].all(axis=0)
        result[f"stable0{t}"] = int((ok[0] & through).sum())
        result[f"durable_fix0{t}"] = int((~ok[0] & through).sum())
    result["retained_fix023"] = int((~ok[0] & ok[2] & ok[3]).sum())
    return result


def probe(train_states, train_y, states, y):
    """Per-exit linear decoding, scored against the training class proportions.

    Remove coordinates 12 and 13. Use a train-only intercept and ridge penalty
    of 0.01 times mean diagonal of the centered training Gram matrix.
    """
    train_y, y = _labels(train_y), _labels(y)
    train_states, states = np.asarray(train_states), np.asarray(states)
    for x, labels in ((train_states, train_y), (states, y)):
        if (x.ndim != 3 or x.shape[:2] != (4, len(labels)) or x.shape[2] < 14
                or x.shape[2] != train_states.shape[2] or not np.isfinite(x).all()):
            raise ValueError("expected finite states[4, batch, width] with shared width >= 14")
    target, test = np.eye(16)[train_y], np.eye(16)[y]
    prior = target.mean(axis=0)
    total = float(np.sum((test-prior)**2))
    result = {}
    for t in range(4):
        x = np.delete(train_states[t], (12, 13), axis=1).astype(float)
        v = np.delete(states[t], (12, 13), axis=1).astype(float)
        mean = x.mean(axis=0)
        x -= mean
        gram = x.T @ x
        ridge = 0.01 * np.trace(gram) / len(gram)
        if ridge > 0:
            gram.flat[::len(gram)+1] += ridge
            coef = np.linalg.solve(gram, x.T @ (target-prior))
            pred = (v-mean) @ coef + prior
        else:
            pred = np.broadcast_to(prior, test.shape)
        result[f"probe_acc{t}"] = float(np.mean(pred.argmax(axis=1) == y))
        result[f"probe_r2_{t}"] = 1 - float(np.sum((test-pred)**2))/total if total else None
    return result
