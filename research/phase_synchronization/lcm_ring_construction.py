"""Sparse Original-ARC construction: rings of periods 3 and 5 share one multiplier.

Width 28. Ring A 3 pairs (0,1),(2,3),(4,5); ring B 5 pairs (6,7),(8,9),(10,11),(14,15),(16,17);
output pair (12,13); shared multiplier pairs P+ (18,19), P- (20,21). At each update the
differences of current A0 and B0 feed P+/P-; the next output reads (sum P+ - sum P-)=a*b.
Output sequence for t>=2 is u[-(t-2) mod 3] * v[-(t-2) mod 5], covering all 15 pairs in
lcm(3,5)=15 steps. Phase shift of ring B changes pairing; shared readout block zeroes all.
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
RA = [(0, 1), (2, 3), (4, 5)]
RB = [(6, 7), (8, 9), (10, 11), (14, 15), (16, 17)]
P_PLUS, P_MINUS = (18, 19), (20, 21)


def diff_edge(w, src, dst):
    a, b = src; c, d = dst
    w[c, a] += .5; w[c, b] -= .5; w[d, a] -= .5; w[d, b] += .5


def add_linear_pair(w, coeffs, dst):
    c, d = dst
    for src, k in coeffs:
        w[c, src] += k; w[d, src] -= k


def build():
    w = np.zeros((N, N))
    for ring in (RA, RB):
        L = len(ring)
        for i in range(L):
            diff_edge(w, ring[i], ring[(i + 1) % L])
    # a=(h0-h1)/2 from A0=(0,1), b=(h6-h7)/2 from B0
    dz = .25
    add_linear_pair(w, [(0, dz), (1, -dz), (6, dz), (7, -dz)], P_PLUS)
    add_linear_pair(w, [(0, dz), (1, -dz), (6, -dz), (7, dz)], P_MINUS)
    for coord, sgn in ((18, 1), (19, 1), (20, -1), (21, -1)):
        w[12, coord] += sgn / SQRT2
        w[13, coord] -= sgn / SQRT2
    return w


def init(u, v, shift_b=0):
    h = np.zeros(N)
    for i, (p, q) in enumerate(RA):
        h[p], h[q] = u[i], -u[i]
    for j, (p, q) in enumerate(RB):
        val = v[(j + shift_b) % 5]
        h[p], h[q] = val, -val
    return h


def simulate(w, h, T):
    outs = []
    max_pre = 0.0
    for _ in range(T):
        pre = h @ w.T
        max_pre = max(max_pre, float(np.max(np.abs(pre))))
        h, _ = activation(pre)
        outs.append(float((h[12] - h[13]) / SQRT2))
    return np.array(outs), max_pre


def main():
    rng = np.random.default_rng(20261230)
    u = rng.uniform(-0.4, 0.4, 3)
    v = rng.uniform(-0.4, 0.4, 5)
    w = build()
    T = 17
    outs, max_pre = simulate(w, init(u, v), T)
    exp = np.array([0.0] + [u[(-s) % 3] * v[(-s) % 5] for s in range(0, T - 1)])
    err = float(np.max(np.abs(outs - exp)))
    # unique combinations in first 15 products (s=0..14)
    s_values = [(u[(-s) % 3], v[(-s) % 5]) for s in range(15)]
    unique = len(set((round(a, 12), round(b, 12)) for a, b in s_values))
    expected_pairs = {(round(u[i], 12), round(v[j], 12)) for i in range(3) for j in range(5)}
    # phase shift B by one: expected u[-s]*v[(1-s)%5]
    out_shift, _ = simulate(w, init(u, v, shift_b=1), T)
    exp_shift = np.array([0.0] + [u[(-s) % 3] * v[(1 - s) % 5] for s in range(0, T - 1)])
    err_shift = float(np.max(np.abs(out_shift - exp_shift)))
    # block readout
    wb = w.copy(); wb[12, :] = 0; wb[13, :] = 0
    out_block, _ = simulate(wb, init(u, v), T)
    res = {
        "nonzero_weights": int(np.count_nonzero(w)),
        "sequence_max_abs_err": err,
        "phase_shift_B1_max_abs_err": err_shift,
        "max_abs_preactivation": max_pre,
        "unique_pairs_in_15_steps": unique,
        "all_15_pairs_visit_once": len(set(s_values)) == 15 and len(expected_pairs) == 15,
        "first_16_outputs": [float(x) for x in outs],
        "readout_block_max_abs": float(np.max(np.abs(out_block))),
        "verdict": {"sequence_matches": err < 1e-14, "phase_shift_matches": err_shift < 1e-14,
                    "all_pairs_visited": unique == 15, "block_zeroes_outputs": float(np.max(np.abs(out_block))) == 0.0,
                    "central_bound": max_pre <= 0.5},
    }
    res["verdict"]["pass"] = all(res["verdict"].values())
    (HERE / "lcm_ring_results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    assert res["verdict"]["pass"]


if __name__ == "__main__":
    main()
