"""PS02 prerequisite: zero-learning analytical feasibility witnesses for teacher candidates.

Fixed ARC activation/readout, inputs u,v,w at coords 0,1,2 (rest zero). Builds sparse
constructions for the PLAN.md PS02 teacher candidates at times in {2,4,6,8}:
u^2, v^2, w^2, uv, (u+v)^2/2, u^2+v^2 at t=2; u^4 at t=4 (square6 attains u^4 at t=3;
the t=4 witness below delays it one step). Verifies FP64 over N=14/28/56/112.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arc.core import rollout  # noqa: E402

HERE = Path(__file__).resolve().parent
SQRT2 = math.sqrt(2.0)


def readout_from_sum(w, pair, gain=1.0):
    p, q = pair
    k = gain / SQRT2
    w[12, p] += k; w[12, q] += k
    w[13, p] -= k; w[13, q] -= k


def readout_from_diff(w, pair, gain=1.0):
    """output next step = gain*(h_p - h_q)/2 -> z12 = gain*(h_p-h_q)/(2 sqrt2)."""
    p, q = pair
    k = gain / (2 * SQRT2)
    w[12, p] += k; w[12, q] -= k
    w[13, p] -= k; w[13, q] += k


def build(name, n):
    w = np.zeros((n, n))
    if name in ("u2", "v2", "w2", "u2+v2"):
        # pairs for requested inputs: A=(3,4), B=(5,6)
        inputs = {"u2": (0,), "v2": (1,), "w2": (2,), "u2+v2": (0, 1)}[name]
        for k, src in enumerate(inputs):
            p, q = (3 + 2 * k, 4 + 2 * k)
            w[p, src] += 1.0; w[q, src] -= 1.0
            readout_from_sum(w, (p, q), 1.0)
    elif name == "uv":
        # q+=(u+v)/2 pair (3,4); q-=(u-v)/2 pair (5,6)
        w[3, 0] += .5; w[3, 1] += .5; w[4, 0] -= .5; w[4, 1] -= .5
        w[5, 0] += .5; w[5, 1] -= .5; w[6, 0] -= .5; w[6, 1] += .5
        readout_from_sum(w, (3, 4), 1.0)
        readout_from_sum(w, (5, 6), -1.0)
    elif name == "half_uv_square":
        # (u+v)^2/2: q=(u+v)/2 pair (3,4); sum=q^2=(u+v)^2/4; gain 2
        w[3, 0] += .5; w[3, 1] += .5; w[4, 0] -= .5; w[4, 1] -= .5
        readout_from_sum(w, (3, 4), 2.0)
    elif name == "u4":
        # t1 pair (3,4) diff/2=u, sum=u^2
        w[3, 0] += 1; w[4, 0] -= 1
        # t2 pair (5,6) z=sum(3,4)=u^2 -> diff/2=u^2, sum=u^4
        w[5, 3] += 1; w[5, 4] += 1; w[6, 3] -= 1; w[6, 4] -= 1
        # t3 pair (7,8) z=sum(5,6)=u^4 -> diff/2=u^4
        w[7, 5] += 1; w[7, 6] += 1; w[8, 5] -= 1; w[8, 6] -= 1
        # t4 readout linear difference of pair(7,8) = u^4
        readout_from_diff(w, (7, 8), 1.0)
    else:
        raise ValueError(name)
    return w


def target(name, u, v, w_):
    if name == "u2": return u * u
    if name == "v2": return v * v
    if name == "w2": return w_ * w_
    if name == "u2+v2": return u * u + v * v
    if name == "uv": return u * v
    if name == "half_uv_square": return 0.5 * (u + v) ** 2
    if name == "u4": return u ** 4
    raise ValueError(name)


def main():
    rng = np.random.default_rng(20261227)
    batch = 2048
    u = rng.uniform(-0.5, 0.5, batch)
    v = rng.uniform(-0.5, 0.5, batch)
    wv = rng.uniform(-0.5, 0.5, batch)
    cases = {"u2": 2, "v2": 2, "w2": 2, "uv": 2, "half_uv_square": 2, "u2+v2": 2, "u4": 4}
    results = {}
    for name, T in cases.items():
        errs = {}
        for n in (14, 28, 56, 112):
            w = build(name, n)
            x = np.zeros((batch, n))
            x[:, 0], x[:, 1], x[:, 2] = u, v, wv
            out = rollout(x, w, T)
            y = target(name, u, v, wv)
            errs[str(n)] = float(np.max(np.abs(out[:, T - 1] - y)))
        results[name] = {"time": T, "max_abs_err_by_width": errs,
                         "all_widths_ok": all(e < 1e-12 for e in errs.values())}
        print(name, "T", T, {k: f"{e:.2e}" for k, e in errs.items()})
    out = {"batch": batch, "input_range": [-0.5, 0.5], "cases": results,
           "verdict": {"all_candidates_feasible_at_allowed_times": all(v["all_widths_ok"] for v in results.values())}}
    (HERE / "PS02_FEASIBILITY.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    assert out["verdict"]["all_candidates_feasible_at_allowed_times"]


if __name__ == "__main__":
    main()
