"""PS02 confirmation: shared-DNN MLP control on 20 pre-registered seeds.

Same derived 3-32-tanh-3 MLP (227 params, 192 MAC/example) and protocol as
ps02_mlp_control.py (2048 train, batch32, 6000 Adam updates lr3e-3 clip1,
normalized MSE), seeds 8801-8820 paired with the PS02 20-seed ARC runs.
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
from ps02_mlp_control import H, init_params, forward  # noqa: E402

SEEDS = list(range(8801, 8821))


def run(seed):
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
    return {"seed": seed, "nmse_u2": nms[0], "nmse_v2": nms[1], "nmse_w2": nms[2],
            "max_nmse": float(max(nms)), "pass_001": bool(max(nms) <= 0.01),
            "params": int(sum(p.size for p in params)), "mac_per_example": 3 * H + H * 3}


def main():
    per = [run(s) for s in SEEDS]
    out = {"study": "ps02_mlp_control_confirm", "architecture": "3-32-tanh-3 MLP (derived baseline)",
           "seeds": SEEDS, "updates": UPDATES, "lr": LR, "batch": BATCH,
           "n": len(per), "n_pass": sum(p["pass_001"] for p in per),
           "median_max_nmse": float(np.median([p["max_nmse"] for p in per])),
           "max_max_nmse": float(np.max([p["max_nmse"] for p in per])),
           "params": 227, "mac_per_example": 192, "per_seed": per,
           "limits": "Derived feedforward upper-bound control seeing all inputs simultaneously and outputting all 3 at once; not Original ARC."}
    (HERE / "ps02_mlp_control_confirm_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("n", "n_pass", "median_max_nmse", "max_max_nmse")}, indent=2))


if __name__ == "__main__":
    main()
