"""Trajectory-swap intervention on the trained phase-comm models.

Recipient and donor share B but have A cyclically shifted by one (or share A
with B shifted). At state time t0=4, replace the recipient's top-A (or top-B)
coordinates (from phase_comm_intervention_results.json) with the donor's, then
continue. If those coordinates carry the corresponding signal, later A-dependent
outputs should follow the donor while B outputs follow the recipient; random
same-size coordinate swaps give a control distribution.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from arc.core import activation  # noqa: E402
from phase_comm_learning import draw, targets, ACTIVE, T_PRODUCT1, T_RECALL_A, T_RECALL_B, T_PRODUCT2, HORIZON  # noqa: E402

T0 = 4


def step(w, h):
    h2, _ = activation(h @ w.T)
    return h2


def states_outputs(w, x, steps):
    states = [x.copy()]
    outs = []
    h = x.copy()
    for _ in range(steps):
        h = step(w, h)
        states.append(h.copy())
        outs.append((h[:, 12] - h[:, 13]) / math.sqrt(2.0))
    return np.array(outs).T, states


def continue_out(w, h, steps):
    outs = []
    for _ in range(steps):
        h = step(w, h)
        outs.append((h[:, 12] - h[:, 13]) / math.sqrt(2.0))
    return np.array(outs).T


def main():
    weights = np.load(HERE / "phase_comm_explore12k_cos_weights.npz")
    inter = json.loads((HERE / "phase_comm_intervention_results.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(20261228)
    out = {}
    for seed in (8501, 8502, 8503, 8504, 8505):
        w = weights[f"w56_s{seed}"]
        topA = inter[str(seed)]["topA"]
        topB = inter[str(seed)]["topB"]
        splits = draw(seed, 56)
        x_tr, A_tr, B_tr = splits["train"]
        y_tr = targets(ACTIVE, A_tr, B_tr)
        var = np.array([float(np.var(y_tr[:, k])) for k in range(len(ACTIVE))])
        x_te, A_te, B_te = splits["test"]
        n = 256
        x, A, B = x_te[:n], A_te[:n], B_te[:n]
        # donor A: cyclic shift of A indices; donor B: cyclic shift of B
        def make_x(Avals, Bvals):
            xx = x.copy()
            xx[:, :4] = Avals
            xx[:, 4:8] = Bvals
            return xx
        A_d = np.roll(A, 1, axis=1)  # donor A_i = A_{i-1}
        B_d = np.roll(B, 1, axis=1)
        xA = make_x(A_d, B)
        xB = make_x(A, B_d)
        xAB = make_x(A_d, B_d)
        _, stR = states_outputs(w, x, HORIZON)
        outR, stX = states_outputs(w, xA, HORIZON)
        outB_d, _ = states_outputs(w, xB, HORIZON)
        outAB, _ = states_outputs(w, xAB, HORIZON)
        base_R, _ = states_outputs(w, x, HORIZON)
        h4 = stR[T0]

        def swap(h_donor, coords):
            hp = h4.copy()
            hp[:, coords] = h_donor[T0][:, coords]
            after = continue_out(w, hp, HORIZON - T0)
            full = base_R.copy()
            full[:, T0:] = after
            return full

        def eval_slots(out_full, A_t, B_t):
            # normalized MSE over A-recall (A targets), B-recall (B), products (A*B)
            y = []
            for cols, kind in ((T_PRODUCT1, "p"), (T_RECALL_A, "a"), (T_RECALL_B, "b"), (T_PRODUCT2, "p")):
                for k, c in enumerate(cols):
                    idx = ACTIVE.index(c)
                    if kind == "p":
                        tgt = A_t[:, k] * B_t[:, k]
                    elif kind == "a":
                        tgt = A_t[:, k]
                    else:
                        tgt = B_t[:, k]
                    y.append(float(np.mean((out_full[:, c] - tgt) ** 2)) / var[idx])
            return float(np.mean(y))
        # swap into recipient: donor A / donor B / donor both
        full_Ad = swap(stX, topA)
        full_Bd = swap(states_outputs(w, xB, HORIZON)[1], topB)
        full_ABd = swap(states_outputs(w, xAB, HORIZON)[1], topA + topB)
        # also swap A coords using B-donor? no
        rec = {
            "recipient_to_recipient": eval_slots(base_R, A, B),
            "recipient_to_A_donor": eval_slots(base_R, A_d, B),
            "A_swap_topA_to_recipient": eval_slots(full_Ad, A, B),
            "A_swap_topA_to_A_donor": eval_slots(full_Ad, A_d, B),
            "B_swap_topB_to_recipient": eval_slots(full_Bd, A, B),
            "B_swap_topB_to_B_donor": eval_slots(full_Bd, A, B_d),
            "AB_swap_topAB_to_recipient": eval_slots(full_ABd, A, B),
            "AB_swap_topAB_to_AB_donor": eval_slots(full_ABd, A_d, B_d),
        }
        # random subset swap controls (same size as topA) at h4 from donor A trajectory
        rand_vals = []
        for _ in range(100):
            cs = list(rng.choice(w.shape[0], len(topA), replace=False))
            full = swap(stX, cs)
            rand_vals.append(eval_slots(full, A, B))
        rec["random_A_swap_to_recipient_mean"] = float(np.mean(rand_vals))
        rec["random_A_swap_to_recipient_p05"] = float(np.percentile(rand_vals, 5))
        out[str(seed)] = rec
        print(seed, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()})
    (HERE / "phase_comm_swap_intervention_results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
