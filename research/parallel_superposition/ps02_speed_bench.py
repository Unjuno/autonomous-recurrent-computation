"""Measured CPU inference latency for trained PS02 joint ARC models vs shared MLP.

Trains the 3-32-tanh-3 MLP (same data/seeds/budget as ps02_mlp_control.py; saves
nothing to disk) and times forward passes on test batch 2048 (numpy, single
thread) for MLP and trained Original ARC width 14/28/56 joint models, 5 repeats.
Reports median wall time, params, analytic MAC/example and test NMSE.
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from arc.core import rollout, AdamState, adam_update  # noqa: E402
from ps02_pilot import draw, TRAIN, BATCH, UPDATES, LR, CLIP  # noqa: E402
from ps02_mlp_control import init_params, forward, H  # noqa: E402


def train_mlp(seed):
    splits = draw(seed, 28)
    x_tr, u_tr, v_tr, w_tr = splits["train"]
    X = np.stack([u_tr, v_tr, w_tr], axis=1)
    y_tr = np.stack([u_tr ** 2, v_tr ** 2, w_tr ** 2], axis=1)
    iv = 1.0 / np.var(y_tr, axis=0)
    params = init_params(seed)
    states = [AdamState.zeros(p) for p in params]
    rng = np.random.default_rng(seed + 2000)
    batch_idx = [rng.integers(0, TRAIN, BATCH) for _ in range(UPDATES)]
    for step in range(UPDATES):
        idx = batch_idx[step]
        Xb, yb = X[idx], y_tr[idx]
        W1, b1, W2, b2 = params
        y, h, a = forward(params, Xb)
        g_y = 2.0 * ((y - yb) * iv[None, :]) / (len(idx) * 3)
        gW2 = h.T @ g_y; gb2 = g_y.sum(axis=0)
        g_h = g_y @ W2.T; g_a = g_h * (1 - h ** 2)
        gW1 = Xb.T @ g_a; gb1 = g_a.sum(axis=0)
        grads = [gW1, gb1, gW2, gb2]
        np_, ns = [], []
        for p, st, gr in zip(params, states, grads):
            a_, b_ = adam_update(p, st, gr, lr=LR, clip=CLIP)
            np_.append(a_); ns.append(b_)
        params, states = np_, ns
    return params


def bench(fn, repeats=5):
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), ts


def main():
    seeds = [8701, 8702, 8703]
    out = {"study": "ps02_speed_bench", "batch": 2048, "device": "cpu_numpy_1thread", "repeats": 5, "seeds": {}}
    for seed in seeds:
        sp = draw(seed, 28)
        x, u, v, wv = sp["test"]
        y = np.stack([u ** 2, v ** 2, wv ** 2], axis=1)
        _xtr, _utr, _vtr, _wtr = sp["train"]
        var = np.var(np.stack([_utr ** 2, _vtr ** 2, _wtr ** 2], axis=1), axis=0)
        res = {}
        # ARC trained joint models for widths 14/28/56
        for width, fn in ((14, "ps02_pilot_w14_weights.npz"), (28, "ps02_pilot_weights.npz"), (56, "ps02_pilot_w56_weights.npz")):
            z = np.load(HERE / fn)
            w = z[f"joint_{seed}"]
            spw = draw(seed, width)
            xw, uw, vw, ww = spw["test"]
            yw = np.stack([uw ** 2, vw ** 2, ww ** 2], axis=1)
            x_trw, utw, vtw, wtw = spw["train"]
            varw = np.var(np.stack([utw ** 2, vtw ** 2, wtw ** 2], axis=1), axis=0)
            tt, ts = bench(lambda w=w, xw=xw: rollout(xw, w, 8))
            outv = rollout(xw, w, 8)
            errs = [float(np.mean((outv[:, c] - yw[:, k]) ** 2) / varw[k]) for k, c in enumerate([1, 3, 5])]
            res[f"arc_w{width}"] = {
                "params": int(width * width), "mac_per_example": int(8 * width * width),
                "median_seconds_batch2048": tt, "repeats": ts, "max_nmse": max(errs),
                "pass": bool(max(errs) <= .01),
            }
        # MLP trained 3-32-tanh-3
        params = train_mlp(seed)
        X = np.stack([u, v, wv], axis=1)
        tt, ts = bench(lambda: forward(params, X))
        yhat, _, _ = forward(params, X)
        errs = [float(np.mean((yhat[:, k] - y[:, k]) ** 2) / var[k]) for k in range(3)]
        res["mlp_3_32_3"] = {
            "params": int(sum(p.size for p in params)), "mac_per_example": int(3 * H + H * 3),
            "median_seconds_batch2048": tt, "repeats": ts, "max_nmse": max(errs),
            "pass": bool(max(errs) <= .01),
        }
        for k in ("arc_w14", "arc_w28", "arc_w56"):
            res[k]["speed_ratio_vs_mlp"] = res[k]["median_seconds_batch2048"] / res["mlp_3_32_3"]["median_seconds_batch2048"]
        out["seeds"][str(seed)] = res
        print(seed, {k: round(v["median_seconds_batch2048"] * 1000, 3) for k, v in res.items()})
    # medians across seeds
    out["medians"] = {}
    for k in ("arc_w14", "arc_w28", "arc_w56", "mlp_3_32_3"):
        out["medians"][k] = {
            "params": out["seeds"]["8701"][k]["params"],
            "mac_per_example": out["seeds"]["8701"][k]["mac_per_example"],
            "median_seconds_batch2048": float(np.median([out["seeds"][str(s)][k]["median_seconds_batch2048"] for s in seeds])),
            "median_max_nmse": float(np.median([out["seeds"][str(s)][k]["max_nmse"] for s in seeds])),
            "pass_count": int(sum(out["seeds"][str(s)][k]["pass"] for s in seeds)),
        }
        if k.startswith("arc"):
            pass
    for k in ("arc_w14", "arc_w28", "arc_w56"):
        out["medians"][k]["speed_ratio_vs_mlp_median"] = out["medians"][k]["median_seconds_batch2048"] / out["medians"]["mlp_3_32_3"]["median_seconds_batch2048"]
    out["limits"] = "CPU numpy singleton timings on batch2048; MLP is a derived upper-bound architecture (simultaneous inputs/outputs), not Original ARC; one measurement session; not equal-constraint superiority."
    (HERE / "PS02_SPEED_BENCH.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["medians"], indent=2))


if __name__ == "__main__":
    main()
