"""PS03 zero-learning intervention-calibration on known sparse Original ARC circuits.

Width 14. Pairs A=(0,1),B=(2,3),C=(4,5) rotate values via the central identities
phi(d)-phi(-d)=2d (difference/retention), phi(d)+phi(-d)=d^2 (sum/square).
Controls: positive (same-update branches retention and square), negative_a
(independent copy ring for square), negative_b (square recomputed from retained
difference in a separate pair), negative_c (two unrelated signals share only the
fixed output path). Detector scans non-readout coordinate pairs at state times and
flags (p,q,t) where a sum-direction perturbation changes the derived output while
leaving future recall unchanged, and a difference perturbation changes future recall.
Also shows output-coordinate blocking is non-specific (kills unrelated outputs).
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
N, T = 14, 16
SQRT2 = math.sqrt(2.0)
RECALL = (1, 4, 7, 10, 13, 16)
DERIVED = (2, 5, 8, 11, 14)


def diff_edge(w, src, dst):
    a, b = src; c, d = dst
    w[c, a] += .5; w[c, b] -= .5; w[d, a] -= .5; w[d, b] += .5


def diff_out(w, src, gain=1.0):
    a, b = src; k = gain / (2 * SQRT2)
    w[12, a] += k; w[12, b] -= k; w[13, a] -= k; w[13, b] += k


def sum_out(w, src, gain=1.0):
    a, b = src; k = gain / SQRT2
    w[12, a] += k; w[12, b] += k; w[13, a] -= k; w[13, b] -= k


A, B, C = (0, 1), (2, 3), (4, 5)
SA, SB, SC = (6, 7), (8, 9), (10, 11)


def build(kind):
    w = np.zeros((N, N))
    if kind == "positive":
        for x, y in ((A, B), (B, C), (C, A)):
            diff_edge(w, x, y)
        diff_out(w, A); sum_out(w, B)
    elif kind == "negative_a":
        for ring in ((A, B, C), (SA, SB, SC)):
            p, q, r = ring
            diff_edge(w, p, q); diff_edge(w, q, r); diff_edge(w, r, p)
        diff_out(w, A); sum_out(w, SB)
    elif kind == "negative_b":
        diff_edge(w, A, B); diff_edge(w, B, C); diff_edge(w, C, A)
        diff_edge(w, A, SA)
        diff_out(w, A); sum_out(w, SA)
    elif kind == "negative_c":
        for ring in ((A, B, C), (SA, SB, SC)):
            p, q, r = ring
            diff_edge(w, p, q); diff_edge(w, q, r); diff_edge(w, r, p)
        diff_out(w, A); diff_out(w, SB)
    else:
        raise ValueError(kind)
    return w


def init(kind, u, v=-0.3):
    x = np.zeros(N)
    x[0], x[1] = u, -u
    if kind == "negative_a":
        x[6], x[7] = u, -u
    if kind == "negative_c":
        x[6], x[7] = v, -v
    return x


def run(w, h, steps):
    outs, states = [], [h.copy()]
    for _ in range(steps):
        h, _ = activation(h @ w.T)
        states.append(h.copy())
        outs.append((h[12] - h[13]) / SQRT2)
    return np.array(outs), states


def detect(w, x):
    base, states = run(w, x, T)
    flagged = set()
    delta = 1e-5
    for p in range(N):
        if p in (12, 13): continue
        for q in range(p + 1, N):
            if q in (12, 13): continue
            for t in range(1, T - 1):
                eff = {}
                for sign, mult in (("sum", 1.0), ("diff", -1.0)):
                    hp = states[t].copy(); hp[p] += delta; hp[q] += mult * delta
                    outs = run(w, hp, T - t)[0]
                    sr = max([abs(outs[tt - t - 1] - base[tt - 1]) for tt in RECALL if tt > t] or [0.0])
                    sd = max([abs(outs[tt - t - 1] - base[tt - 1]) for tt in DERIVED if tt > t] or [0.0])
                    eff[sign] = (sr, sd)
                if eff["sum"][1] > 1e-8 and abs(eff["sum"][0]) < 1e-9 and eff["diff"][0] > 1e-8:
                    flagged.add((p, q))
    return sorted(flagged)


def analytic(kind, t, u, v=-0.3):
    if t % 3 == 1: return u
    if t % 3 == 2: return u * u if kind != "negative_c" else v
    return 0.0


def main():
    us = [-0.4, -0.25, -0.1, 0.1, 0.25, 0.4]
    res = {"controls": {}, "verdict": {}}
    for kind in ("positive", "negative_a", "negative_b", "negative_c"):
        w = build(kind)
        err = 0.0
        for u in us:
            v = -0.3 if kind == "negative_c" else None
            outs, _ = run(w, init(kind, u), T)
            for t in range(1, T + 1):
                err = max(err, abs(outs[t - 1] - analytic(kind, t, u, v or 0.0)))
        rep = init(kind, 0.25)
        flagged = detect(w, rep)
        res["controls"][kind] = {"nonzero_weights": int(np.count_nonzero(w)),
                                 "max_output_err": float(err), "flagged_pairs": [list(x) for x in flagged]}
        print(kind, "err", err, "flagged", flagged)
    # non-specific output blocking test on negative_c
    wc = build("negative_c")
    wb = wc.copy(); wb[12, :] = 0; wb[13, :] = 0
    x_c = init("negative_c", 0.25)
    base_c, _ = run(wc, x_c, T)
    block_c, _ = run(wb, x_c, T)
    res["output_blocking_non_specific"] = {
        "negative_c_baseline_max_abs": float(np.max(np.abs(base_c))),
        "negative_c_blocked_max_abs": float(np.max(np.abs(block_c))),
        "positive_blocked_all_outputs": bool(np.max(np.abs(block_c)) == 0.0),
    }
    v = res["verdict"]
    v["analytic_outputs_match"] = all(c["max_output_err"] < 1e-14 for c in res["controls"].values())
    v["positive_detected_pair_2_3"] = res["controls"]["positive"]["flagged_pairs"] == [[2, 3]]
    v["negatives_not_detected"] = all(res["controls"][k]["flagged_pairs"] == [] for k in ("negative_a", "negative_b", "negative_c"))
    v["single_output_blocking_cannot_distinguish"] = res["output_blocking_non_specific"]["positive_blocked_all_outputs"]
    v["ps03_calibration_pass"] = all(v.values())
    (HERE / "PS03_CALIBRATION.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    assert v["ps03_calibration_pass"]


if __name__ == "__main__":
    main()
