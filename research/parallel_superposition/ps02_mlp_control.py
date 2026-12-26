"""PS02 shared-DNN control: small MLP mapping (u,v,w) -> (u^2,v^2,w^2) at once.

Derived baseline (not Original ARC): 3-32-tanh-3 MLP (227 params including biases),
trained on the same data/seeds/budget (2048 train, seed 8701-8703, batch32,
6000 updates, Adam lr 3e-3 clip1) and normalized MSE as the ARC joint pilot.
It receives all inputs simultaneously and outputs all three values at once, so it
is an upper-bound architecture control, not a single-scalar-time ARC model.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from arc.core import AdamState, adam_update  # noqa: E402
from ps02_pilot import draw, TRAIN, BATCH, UPDATES, LR, CLIP  # noqa: E402

H = 32


def init_params(seed):
    rng = np.random.default_rng(seed + 5000)
    W1 = rng.normal(0, 1 / np.sqrt(3), (3, H)); b1 = np.zeros(H)
    W2 = rng.normal(0, 1 / np.sqrt(H), (H, 3)); b2 = np.zeros(3)
    return W1, b1, W2, b2


def forward(params, x):
    W1, b1, W2, b2 = params
    a = x @ W1 + b1
    h = np.tanh(a)
    y = h @ W2 + b2
    return y, h, a


def main():
    results = {}
    for seed in (8701, 8702, 8703):
        splits = draw(seed, 28)
        x_tr, u_tr, v_tr, w_tr = splits["train"]
        X = np.stack([u_tr, v_tr, w_tr], axis=1)
        y_tr = np.stack([u_tr ** 2, v_tr ** 2, w_tr ** 2], axis=1)
        var = np.var(y_tr, axis=0); iv = 1.0 / var
        params = init_params(seed)
        states = [AdamState.zeros(p) for p in params]
        rng = np.random.default_rng(seed + 2000)
        batch_idx = [rng.integers(0, TRAIN, BATCH) for _ in range(UPDATES)]
        for step in range(UPDATES):
            idx = batch_idx[step]
            Xb, yb = X[idx], y_tr[idx]
            W1, b1, W2, b2 = params
            y, h, a = forward(params, Xb)
            e = (y - yb) * iv[None, :]
            # loss = mean(e*(y-yb)) over batch*3
            g_y = 2.0 * e / (len(idx) * 3)
            gW2 = h.T @ g_y; gb2 = g_y.sum(axis=0)
            g_h = g_y @ W2.T
            g_a = g_h * (1 - h ** 2)
            gW1 = Xb.T @ g_a; gb1 = g_a.sum(axis=0)
            grads = [gW1, gb1, gW2, gb2]
            new_params, new_states = [], []
            for p, st, gr in zip(params, states, grads):
                np_, ns = adam_update(p, st, gr, lr=LR, clip=CLIP)
                new_params.append(np_); new_states.append(ns)
            params, states = new_params, new_states
        x_te, u_te, v_te, w_te = splits["test"]
        Xte = np.stack([u_te, v_te, w_te], axis=1)
        yte = np.stack([u_te ** 2, v_te ** 2, w_te ** 2], axis=1)
        yhat, _, _ = forward(params, Xte)
        nms = [float(np.mean((yhat[:, k] - yte[:, k]) ** 2)) / var[k] for k in range(3)]
        results[str(seed)] = {
            "nmse_u2": nms[0], "nmse_v2": nms[1], "nmse_w2": nms[2],
            "max_nmse": float(max(nms)), "pass_001": bool(max(nms) <= 0.01),
            "params": int(sum(p.size for p in params)),
            "mac_per_example": 3 * H + H * 3,
        }
        print(seed, results[str(seed)])
    out = {"study": "ps02_mlp_control", "architecture": "3-32-tanh-3 MLP (derived baseline)",
           "seeds": [8701, 8702, 8703], "updates": UPDATES, "lr": LR, "batch": BATCH,
           "note": "Inputs all available simultaneously and all 3 outputs computed at once; upper-bound architecture control, not single-scalar-time ARC.",
           "per_seed": results,
           "n_pass": sum(v["pass_001"] for v in results.values()), "n": len(results)}
    (HERE / "ps02_mlp_control_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
