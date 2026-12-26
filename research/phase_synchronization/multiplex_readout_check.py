"""Shared 8-position phase-multiplexed ring with fixed readout vs independent-copy control.

Shared: 8 state pairs rotate 8 independent values; pair0's state sum (its square)
is routed to the fixed readout (12,13), so the readout outputs each memory's square
sequentially in an 8-step cycle. Independent-copy control: 8 self-loop pairs each
preserve one value and compute its square every step (same total state pairs,
fewer edges); any time-invariant linear readout of them is constant over time and
cannot emit the required sequential squares without a selector/time gate or a
shared phase ring. Zero-learning diagnostic.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arc.core import activation  # noqa: E402

HERE = Path(__file__).resolve().parent
N = 28
SQRT2 = math.sqrt(2.0)
PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (14, 15), (16, 17)]


def add_edge(w, src, dst, gain=1.0):
    a, b = src
    c, d = dst
    k = gain / 2.0
    w[c, a] += k; w[c, b] -= k
    w[d, a] -= k; w[d, b] += k


def build_shared():
    w = np.zeros((N, N))
    for i in range(8):
        add_edge(w, PAIRS[i], PAIRS[(i + 1) % 8])
    # readout pair from pair0 sum: z12=(h_p+h_q)/sqrt2, z13=-z12 -> o=sum=h_p+h_q=u^2
    p, q = PAIRS[0]
    w[12, p] += 1 / SQRT2; w[12, q] += 1 / SQRT2
    w[13, p] -= 1 / SQRT2; w[13, q] -= 1 / SQRT2
    return w


def init(u):
    h = np.zeros(N)
    for i, (p, q) in enumerate(PAIRS):
        h[p], h[q] = u[i], -u[i]
    return h


def rollout(w, h, T=16):
    outs = []
    for _ in range(T):
        h, _ = activation(h @ w.T)
        outs.append(float((h[12] - h[13]) / SQRT2))
    return np.array(outs), h


def build_independent():
    w = np.zeros((N, N))
    for i in range(8):
        add_edge(w, PAIRS[i], PAIRS[i])  # self-loop pair preserves value
    return w


def main():
    rng = np.random.default_rng(20261227)
    u = rng.uniform(-0.4, 0.4, 8)
    ws = build_shared()
    outs, _ = rollout(ws, init(u), 16)
    # o_1 = 0 because the raw initial pair (u,-u) sums to 0; for k>=1 (output k+1),
    # h_k pair0 holds u[(-k) mod 8] and its state sum is that square.
    exp = np.array([0.0] + [u[(-k) % 8] ** 2 for k in range(1, 16)])
    err_shared = float(np.max(np.abs(outs - exp)))

    wi = build_independent()
    # independent self-loop pairs: if all squares routed to readout (linear sum), output is constant sum(u_i^2)
    # demonstrate that best time-invariant static linear routing of independent squares cannot match sequence:
    # fit a single constant c to the sequence exp (best static output); residual is the variation.
    c = float(np.mean(exp))
    static_err = float(np.max(np.abs(exp - c)))
    # verify independent self-loop pairs actually preserve values and produce sums squares
    h = init(u)
    ii_err = 0.0
    for _ in range(16):
        h, _ = activation(h @ wi.T)
        for i, (p, q) in enumerate(PAIRS):
            ii_err = max(ii_err, abs((h[p] - h[q]) / 2 - u[i]), abs(h[p] + h[q] - u[i] ** 2))
    res = {
        "shared_ring": {
            "nonzero_weights": int(np.count_nonzero(ws)),
            "active_pair_coords": 16, "readout_coords": 2,
            "sequence_max_abs_err": err_shared,
            "first_8_outputs": [float(x) for x in outs[:8]],
            "expected_first_8": [float(x) for x in exp[:8]],
        },
        "independent_copies_static": {
            "nonzero_weights": int(np.count_nonzero(wi)),
            "active_pair_coords": 16,
            "value_and_square_max_err": float(ii_err),
            "best_static_constant_fit": c,
            "max_residual_to_required_sequence": static_err,
            "can_emit_required_sequence_without_selector": False,
        },
        "verdict": {
            "shared_ring_emits_sequential_squares": bool(err_shared < 1e-14),
            "independent_pairs_preserve_and_square": bool(ii_err < 1e-14),
            "independent_static_fails_sequence": bool(static_err > 1e-2),
        },
    }
    res["verdict"]["pass"] = all(res["verdict"].values())
    (HERE / "multiplex_readout_results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    assert res["verdict"]["pass"]


if __name__ == "__main__":
    main()
