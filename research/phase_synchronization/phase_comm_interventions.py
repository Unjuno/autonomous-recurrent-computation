"""Causal intervention diagnostics on the trained cosine phase-comm models.

At an intermediate state time t0=4 (after 4 updates) on test samples:
1. coordinate sensitivity attribution for A-recall vs B-recall;
2. blocking top A / top B / random coordinate subsets;
3. approximate one-step phase-shift of the A/B coordinate subsets by replacing
   their state with the neighbouring-time baseline state (h3 or h5);
4. same-size random replacement controls.

This is a first diagnostic attempt on dense learned Original-ARC models; it is
not a proof of internal loops/phases. All metrics are normalized by the
training target variances used in training (from phase_comm_learning).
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
from phase_comm_learning import (draw, targets, ACTIVE, T_PRODUCT1, T_RECALL_A,  # noqa: E402
                                 T_RECALL_B, T_PRODUCT2, HORIZON)

T0 = 4  # zero-based state index: state after 4 updates; all required outputs are after t>4


def step(w, h):
    h2, _ = activation(h @ w.T)
    return h2


def states_and_outputs(w, x, steps):
    states = [x.copy()]
    outs = []
    h = x.copy()
    for _ in range(steps):
        h = step(w, h)
        states.append(h.copy())
        outs.append((h[:, 12] - h[:, 13]) / math.sqrt(2.0))
    return np.array(outs).T, states  # outs (B, steps)


def continue_outputs(w, h, steps):
    outs = []
    for _ in range(steps):
        h = step(w, h)
        outs.append((h[:, 12] - h[:, 13]) / math.sqrt(2.0))
    return np.array(outs).T


def norm_mse(out, y, var):
    return float(np.mean((out - y) ** 2 / var[None, :]))


def main():
    weights = np.load(HERE / "phase_comm_explore12k_cos_weights.npz")
    seeds = [8501, 8502, 8503, 8504, 8505]
    results = {}
    rng = np.random.default_rng(20261227)
    for seed in seeds:
        w = weights[f"w56_s{seed}"]
        splits = draw(seed, 56)
        x_tr, A_tr, B_tr = splits["train"]
        y_tr = targets(ACTIVE, A_tr, B_tr)
        var = np.array([float(np.var(y_tr[:, k])) for k in range(len(ACTIVE))])
        x_te, A_te, B_te = splits["test"]
        sub = 256
        x, A, B = x_te[:sub], A_te[:sub], B_te[:sub]
        y_all = targets(ACTIVE, A, B)
        v = var
        out_base, states = states_and_outputs(w, x, HORIZON)
        # helper to evaluate required outputs from a complete output array (B,27)
        def metric(out):
            # returns normalized MSE for product slots, recall A, recall B
            def nm(cols):
                idx = [ACTIVE.index(c) for c in cols]
                # out columns are zero-based time; ACTIVE are zero-based columns
                return float(np.mean([np.mean((out[:, c] - y_all[:, i]) ** 2) / v[i] for c, i in zip(cols, idx)]))
            return {"prod1": nm(T_PRODUCT1), "prod2": nm(T_PRODUCT2),
                    "recall_A": nm(T_RECALL_A), "recall_B": nm(T_RECALL_B)}
        base_m = metric(out_base)
        h0 = x
        h_t0 = states[T0]
        # 1. coordinate sensitivity at t0
        coords = list(range(w.shape[0]))
        sens_A, sens_B, sens_prod = [], [], []
        delta = 0.02
        for j in coords:
            hp = h_t0.copy()
            hp[:, j] += delta
            outs_after = continue_outputs(w, hp, HORIZON - T0)
            # offset: outs_after[:,k] corresponds time T0+1+k; required cols >T0
            def arr_for(cols):
                idx = [c - T0 - 1 for c in cols if c > T0]
                return outs_after[:, idx], out_base[:, [c for c in cols if c > T0]]
            def eff(cols):
                n, b = arr_for(cols)
                return float(np.mean((n - b) ** 2))
            sens_A.append(eff(T_RECALL_A))
            sens_B.append(eff(T_RECALL_B))
            sens_prod.append(eff(T_PRODUCT1) + eff(T_PRODUCT2))
        sens_A = np.array(sens_A); sens_B = np.array(sens_B); sens_prod = np.array(sens_prod)
        topA = list(np.argsort(sens_A)[-4:][::-1])
        topB = list(np.argsort(sens_B)[-4:][::-1])
        topP = list(np.argsort(sens_prod)[-4:][::-1])
        # 2. blocking top A/B/P/random
        def block_effect(coord_list):
            hp = h_t0.copy()
            hp[:, coord_list] = 0.0
            out_after = continue_outputs(w, hp, HORIZON - T0)
            out_full = out_base.copy()
            out_full[:, T0:] = out_after
            return metric(out_full)
        blk = {"A": block_effect(topA), "B": block_effect(topB), "P": block_effect(topP)}
        # random subsets of size 4 zeroing
        rand_block = []
        for _ in range(100):
            cs = list(rng.choice(w.shape[0], 4, replace=False))
            m = block_effect(cs)
            rand_block.append(m["prod1"] + m["prod2"] + m["recall_A"] + m["recall_B"])
        # 3. phase-shift attempt by replacing subset at t0 with state at t0+1 (advance) or t0-1 (retard)
        h_prev, h_next = states[T0 - 1], states[T0 + 1]
        def phase_shift(coord_list, source_h):
            hp = h_t0.copy()
            hp[:, coord_list] = source_h[:, coord_list]
            out_after = continue_outputs(w, hp, HORIZON - T0)
            out_full = out_base.copy()
            out_full[:, T0:] = out_after
            return metric(out_full), out_full
        phase = {}
        for label, cl, src in (("A_adv", topA, h_next), ("A_ret", topA, h_prev),
                               ("B_adv", topB, h_next), ("B_ret", topB, h_prev)):
            phase[label] = phase_shift(cl, src)[0]
        # both subsets shifted with same direction (aligned preservation attempt)
        def phase_both(adv=True):
            src = h_next if adv else h_prev
            hp = h_t0.copy()
            hp[:, topA] = src[:, topA]
            hp[:, topB] = src[:, topB]
            out_after = continue_outputs(w, hp, HORIZON - T0)
            out_full = out_base.copy()
            out_full[:, T0:] = out_after
            return metric(out_full), out_full
        phase["both_adv"] = phase_both(True)[0]
        phase["both_ret"] = phase_both(False)[0]
        # Evaluate shifted-target predictions for product/recall slots after A_adv etc.
        # Candidate cyclic shifts s in {-1,+1}: A_i -> A_{i+s}, B_i -> B_{i+s}
        def shifted_target_metric(out_full, shiftA=0, shiftB=0):
            # build shifted targets for required slots using current batch A,B
            def roll(arr, s):
                return np.roll(arr, -s, axis=1) if s else arr
            # product slots T_PRODUCT1/2 targets A_i*B_i -> roll A,B by shifts
            errs = []
            for cols, kind in ((T_PRODUCT1, "p"), (T_PRODUCT2, "p")):
                for k, c in enumerate(cols):
                    tgt = roll(A, shiftA)[:, k] * roll(B, shiftB)[:, k]
                    idx = ACTIVE.index(c)
                    errs.append(float(np.mean((out_full[:, c] - tgt) ** 2)) / var[idx])
            for cols, arr in ((T_RECALL_A, A), (T_RECALL_B, B)):
                sh = shiftA if cols is T_RECALL_A else shiftB
                for k, c in enumerate(cols):
                    tgt = roll(arr, sh)[:, k]
                    idx = ACTIVE.index(c)
                    errs.append(float(np.mean((out_full[:, c] - tgt) ** 2)) / var[idx])
            return float(np.mean(errs))
        # shifted-target comparison under phase interventions
        _, out_Aadv = phase_shift(topA, h_next)
        _, out_Aret = phase_shift(topA, h_prev)
        _, out_Badv = phase_shift(topB, h_next)
        _, out_Bret = phase_shift(topB, h_prev)
        _, out_both = phase_both(True)
        phase_targets = {
            "baseline_to_base": shifted_target_metric(out_base, 0, 0),
            "A_adv_to_base": shifted_target_metric(out_Aadv, 0, 0),
            "A_adv_to_shift+1": shifted_target_metric(out_Aadv, 1, 0),
            "A_adv_to_shift-1": shifted_target_metric(out_Aadv, -1, 0),
            "A_ret_to_base": shifted_target_metric(out_Aret, 0, 0),
            "A_ret_to_shift+1": shifted_target_metric(out_Aret, 1, 0),
            "A_ret_to_shift-1": shifted_target_metric(out_Aret, -1, 0),
            "B_adv_to_base": shifted_target_metric(out_Badv, 0, 0),
            "B_adv_to_shift+1": shifted_target_metric(out_Badv, 0, 1),
            "B_ret_to_shift-1": shifted_target_metric(out_Bret, 0, -1),
            "both_adv_to_base": shifted_target_metric(out_both, 0, 0),
            "both_adv_to_shift+1+1": shifted_target_metric(out_both, 1, 1),
        }
        results[str(seed)] = {
            "base": base_m, "topA": [int(i) for i in topA], "topB": [int(i) for i in topB], "topP": [int(i) for i in topP],
            "sens_topA_mean": float(np.mean(sens_A[topA])), "sens_topB_mean": float(np.mean(sens_B[topB])),
            "block": blk, "random_block_total_mean": float(np.mean(rand_block)), "random_block_p95": float(np.percentile(rand_block, 95)),
            "phase": phase, "phase_targets": phase_targets,
        }
        print(f"seed {seed}: base prod {base_m['prod1']:.4f}/{base_m['prod2']:.4f} rec {base_m['recall_A']:.4f}/{base_m['recall_B']:.4f}; topA {topA} topB {topB}")
        print("  block A", {k: round(x, 4) for k, x in blk["A"].items()},
              "B", {k: round(x, 4) for k, x in blk["B"].items()},
              "rand95", round(float(np.percentile(rand_block, 95)), 4))
        print("  phase", {k: round(v["prod2"], 4) for k, v in phase.items()}, "targets", {k: round(x, 4) for k, x in phase_targets.items()})
    (HERE / "phase_comm_intervention_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
