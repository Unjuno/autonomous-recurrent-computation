"""T0: calibrate the same-update reuse detector on known sparse Original-ARC circuits.

All circuits are width-14 Original ARC objects: h_{t+1}=phi(W h_t), h0=x one-shot,
fixed readout (h[12]-h[13])/sqrt(2).  Sparse constructions are diagnostics only.
"""
from __future__ import annotations
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from arc.core import activation, READ  # noqa: E402

N = 14
SQRT2 = math.sqrt(2.0)
T = 16
RECALL_TIMES = (1, 4, 7, 10, 13, 16)   # 1-based output indices
DERIVED_TIMES = (2, 5, 8, 11, 14)
DELTA = 1e-5
EPS_EFFECT = 1e-8


def diff_edge(w, src, dst):
    """Send half-difference (h_a-h_b)/2 to dst preactivations (+q,-q)."""
    a, b = src
    c, d = dst
    w[c, a] += 0.5
    w[c, b] -= 0.5
    w[d, a] -= 0.5
    w[d, b] += 0.5


def diff_to_readout(w, src, gain=1.0):
    """Make the next fixed output equal gain*(h_a-h_b)/2."""
    a, b = src
    k = gain / (2.0 * SQRT2)
    w[12, a] += k
    w[12, b] -= k
    w[13, a] -= k
    w[13, b] += k


def sum_to_readout(w, src, gain=1.0):
    """Make the next fixed output equal gain*(h_a+h_b)."""
    a, b = src
    k = gain / SQRT2
    w[12, a] += k
    w[12, b] += k
    w[13, a] -= k
    w[13, b] -= k


A, B, C = (0, 1), (2, 3), (4, 5)
SA, SB, SC = (6, 7), (8, 9), (10, 11)


def build_positive():
    w = np.zeros((N, N))
    diff_edge(w, A, B)
    diff_edge(w, B, C)
    diff_edge(w, C, A)
    diff_to_readout(w, A)       # recall u from the retained difference
    sum_to_readout(w, B)        # square u^2 from the same pair update that carries u
    return w, [A]


def build_negative_a():
    w = np.zeros((N, N))
    for p, q, r in ((A, B, C), (SA, SB, SC)):
        diff_edge(w, p, q)
        diff_edge(w, q, r)
        diff_edge(w, r, p)
    diff_to_readout(w, A)
    sum_to_readout(w, SB)
    return w, [A, SA]


def build_negative_b():
    w = np.zeros((N, N))
    diff_edge(w, A, B)
    diff_edge(w, B, C)
    diff_edge(w, C, A)
    diff_edge(w, A, SA)  # separate squarer receives only the retained difference
    diff_to_readout(w, A)
    sum_to_readout(w, SA)
    return w, [A]


def build_negative_c():
    w = np.zeros((N, N))
    for p, q, r in ((A, B, C), (SA, SB, SC)):
        diff_edge(w, p, q)
        diff_edge(w, q, r)
        diff_edge(w, r, p)
    diff_to_readout(w, A)
    diff_to_readout(w, SB)
    return w, [A, SA]


def rollout_from(w, h, steps):
    """Outputs at the next `steps` updates starting from state h (time 0 state)."""
    out = []
    h = np.asarray(h, dtype=float)
    for _ in range(steps):
        h, _ = activation(h @ w.T)
        out.append((h[READ[0]] - h[READ[1]]) / SQRT2)
    return np.asarray(out)


def rollout_with_states(w, x, steps):
    states = [np.asarray(x, dtype=float).copy()]
    h = states[0]
    out = []
    for _ in range(steps):
        h, _ = activation(h @ w.T)
        states.append(h.copy())
        out.append((h[READ[0]] - h[READ[1]]) / SQRT2)
    return np.asarray(out), states


def initial_state(u, v=None):
    x = np.zeros(N)
    x[0], x[1] = u, -u
    if v is not None:
        x[6], x[7] = v, -v
    return x


def analytic_output(control, t, u, v=None):
    """Closed-form readout at 1-based output time t from the identities."""
    if t % 3 == 1:
        return u
    if t % 3 == 2:
        return u * u if control != "negative_c_shared_output" else v
    return 0.0


def detect(w, x, recall_times=RECALL_TIMES, derived_times=DERIVED_TIMES):
    """Find (pair,t) whose sum component feeds a derived output while its
    difference carries a later recall output, with sum perturbation leaving
    future recall unchanged.  Candidate pairs exclude the fixed readout coords."""
    base, states = rollout_with_states(w, x, T)
    coords = [i for i in range(N) if i not in READ]
    flagged = []
    best = None
    for p in coords:
        for q in coords:
            if q <= p:
                continue
            for t in range(1, T - 1):
                hs = states[t]
                for sign in ("sum", "diff"):
                    hp = hs.copy()
                    hp[p] += DELTA
                    hp[q] += DELTA if sign == "sum" else -DELTA
                    outs = rollout_from(w, hp, T - t)
                    # outs[k] is output at time t+1+k
                    sr = max([abs(outs[tt - t - 1] - base[tt - 1])
                              for tt in recall_times if tt > t] or [0.0])
                    sd = max([abs(outs[tt - t - 1] - base[tt - 1])
                              for tt in derived_times if tt > t] or [0.0])
                    if sign == "sum":
                        sum_rec, sum_der = sr, sd
                    else:
                        diff_rec, diff_der = sr, sd
                if sum_der > EPS_EFFECT and abs(sum_rec) < 1e-9 and diff_rec > EPS_EFFECT:
                    flagged.append((int(p), int(q), int(t), float(sum_der), float(sum_rec), float(diff_rec), float(diff_der)))
                score = min(sum_der, diff_rec) if abs(sum_rec) < 1e-9 else 0.0
                if best is None or score > best[0]:
                    best = (score, int(p), int(q), int(t), float(sum_der), float(sum_rec), float(diff_rec), float(diff_der))
    # unique coordinate pairs that show the causal signature at some time
    pairs = sorted({(f[0], f[1]) for f in flagged})
    return {"flagged_sites": len(flagged), "flagged_pairs": pairs,
            "first_sites": flagged[:8],
            "best": None if best is None else {"p": best[1], "q": best[2], "t": best[3],
                                               "sum_derived": best[4], "sum_recall": best[5],
                                               "diff_recall": best[6], "diff_derived": best[7]}}


def block_output(w):
    wb = w.copy()
    wb[12, :] = 0.0
    wb[13, :] = 0.0
    return wb


def main():
    us = [-0.4, -0.25, -0.1, 0.1, 0.25, 0.4]
    vs = [-0.3, 0.2]
    controls = {
        "positive": build_positive(),
        "negative_a_independent_copy": build_negative_a(),
        "negative_b_recompute_from_difference": build_negative_b(),
        "negative_c_shared_output": build_negative_c(),
    }
    rows = []
    summary = {"controls": {}, "identity_check": {}, "T": T, "delta": DELTA,
               "recall_times": list(RECALL_TIMES), "derived_times": list(DERIVED_TIMES)}
    # exact activation identities on the central interval
    q = np.linspace(-0.5, 0.5, 2001)
    hp, _ = activation(q)
    hm, _ = activation(-q)
    summary["identity_check"] = {
        "difference_max_abs_err": float(np.max(np.abs((hp - hm) - 2 * q))),
        "sum_max_abs_err": float(np.max(np.abs((hp + hm) - q * q))),
    }
    for name, (w, init_pairs) in controls.items():
        worst = 0.0
        mx = 0.0
        for u in us:
            vlist = vs if name == "negative_c_shared_output" else [None]
            for v in vlist:
                if name == "negative_a_independent_copy":
                    x = initial_state(u, u)  # second independent ring gets its own copy
                else:
                    x = initial_state(u, v)
                out, states_v = rollout_with_states(w, x, T)
                mx = max(mx, float(np.max(np.abs(np.array(states_v[:-1]) @ w.T))))
                for t in range(1, T + 1):
                    exp = analytic_output(name, t, u, v)
                    err = abs(out[t - 1] - exp)
                    worst = max(worst, float(err))
                    rows.append({"control": name, "u": u, "v": "" if v is None else v,
                                 "time": t, "output": float(out[t - 1]),
                                 "analytic": float(exp), "abs_err": float(err)})
        # detector summary on a representative u (0.25) for A/B/P; both u,v for C
        if name == "negative_c_shared_output":
            x = initial_state(0.25, -0.3)
        else:
            x = initial_state(0.25)
        det = detect(w, x)
        s = {"nonzero_weights": int(np.count_nonzero(w)), "max_abs_output_error": worst,
             "max_abs_preactivation": mx, "detector": det}
        if name == "negative_c_shared_output":
            base, _ = rollout_with_states(w, x, T)
            wb = block_output(w)
            blocked, _ = rollout_with_states(wb, x, T)
            u_slots = [t for t in range(1, T + 1) if t % 3 == 1]
            v_slots = [t for t in range(1, T + 1) if t % 3 == 2]
            s["output_block"] = {
                "u_slots": u_slots,
                "v_slots": v_slots,
                "max_abs_before_u": float(max(abs(base[t - 1]) for t in u_slots)),
                "max_abs_before_v": float(max(abs(base[t - 1]) for t in v_slots)),
                "max_abs_after_all": float(np.max(np.abs(blocked))),
                "all_outputs_destroyed": bool(np.max(np.abs(blocked)) == 0.0),
            }
        summary["controls"][name] = s

    # verdicts
    pos_ok = [list(p) for p in summary["controls"]["positive"]["detector"]["flagged_pairs"]] == [[2, 3]]
    neg_a_ok = summary["controls"]["negative_a_independent_copy"]["detector"]["flagged_sites"] == 0
    neg_b_ok = summary["controls"]["negative_b_recompute_from_difference"]["detector"]["flagged_sites"] == 0
    neg_c_det = summary["controls"]["negative_c_shared_output"]["detector"]["flagged_sites"] == 0
    neg_c_block = summary["controls"]["negative_c_shared_output"]["output_block"]["all_outputs_destroyed"]
    err_ok = all(summary["controls"][k]["max_abs_output_error"] < 1e-12 for k in controls)
    summary["verdict"] = {
        "analytic_identity_ok": summary["identity_check"]["difference_max_abs_err"] < 1e-14 and summary["identity_check"]["sum_max_abs_err"] < 1e-14,
        "all_analytic_outputs_match_fp64": bool(err_ok),
        "positive_detected": bool(pos_ok),
        "negative_a_not_detected": bool(neg_a_ok),
        "negative_b_not_detected": bool(neg_b_ok),
        "negative_c_not_detected": bool(neg_c_det),
        "negative_c_output_block_breaks_unrelated": bool(neg_c_block),
    }
    summary["verdict"]["t0_pass"] = bool(all(summary["verdict"].values()))

    np.savez(HERE / "t0_weights.npz", **{name: w for name, (w, _) in controls.items()})
    with open(HERE / "t0_outputs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["control", "u", "v", "time", "output", "analytic", "abs_err"])
        wr.writeheader()
        wr.writerows(rows)
    sha = hashlib.sha256((HERE / "t0_detector.py").read_bytes()).hexdigest()
    summary["code_sha256"] = sha
    (HERE / "t0_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    assert summary["verdict"]["t0_pass"], summary["verdict"]


if __name__ == "__main__":
    main()
