"""PS03 confirmation: causal interventions on 20 pre-registered cosine phase-comm models.

Same protocol as phase_comm_interventions.py (width 56, T0=4, batch 256,
single-coordinate delta sensitivity, top4 blocking, random-size4 controls,
neighbour-state phase-shift replacement and shifted-target metrics) applied to
phase_comm_confirm_cos_weights.npz seeds 8601-8620 (trained by the pre-registered
cosine 12,000-update confirmation).
"""
from __future__ import annotations
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from arc.core import activation  # noqa: E402
from phase_comm_learning import (draw, targets, ACTIVE, T_PRODUCT1, T_RECALL_A,  # noqa: E402
                                 T_RECALL_B, T_PRODUCT2, HORIZON)
from phase_comm_interventions import (T0, step, states_and_outputs, continue_outputs)  # noqa: E402

SEEDS = list(range(8601, 8621))


def run_seed(seed):
    weights = np.load(HERE / "phase_comm_confirm_cos_weights.npz")
    w = weights[f"w56_s{seed}"]
    rng = np.random.default_rng(20261227 + seed)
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

    def metric(out):
        def nm(cols):
            idx = [ACTIVE.index(c) for c in cols]
            return float(np.mean([np.mean((out[:, c] - y_all[:, i]) ** 2) / v[i] for c, i in zip(cols, idx)]))
        return {"prod1": nm(T_PRODUCT1), "prod2": nm(T_PRODUCT2),
                "recall_A": nm(T_RECALL_A), "recall_B": nm(T_RECALL_B)}

    base_m = metric(out_base)
    h_t0 = states[T0]
    coords = list(range(w.shape[0]))
    sens_A, sens_B, sens_prod = [], [], []
    delta = 0.02
    for j in coords:
        hp = h_t0.copy()
        hp[:, j] += delta
        outs_after = continue_outputs(w, hp, HORIZON - T0)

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

    def block_effect(coord_list):
        hp = h_t0.copy()
        hp[:, coord_list] = 0.0
        out_after = continue_outputs(w, hp, HORIZON - T0)
        out_full = out_base.copy()
        out_full[:, T0:] = out_after
        return metric(out_full)

    blk = {"A": block_effect(topA), "B": block_effect(topB), "P": block_effect(topP)}
    rand_block = []
    for _ in range(100):
        cs = list(rng.choice(w.shape[0], 4, replace=False))
        m = block_effect(cs)
        rand_block.append(m["prod1"] + m["prod2"] + m["recall_A"] + m["recall_B"])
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

    def shifted_target_metric(out_full, shiftA=0, shiftB=0):
        def roll(arr, s):
            return np.roll(arr, -s, axis=1) if s else arr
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
    return str(seed), {
        "base": base_m, "topA": [int(i) for i in topA], "topB": [int(i) for i in topB], "topP": [int(i) for i in topP],
        "sens_topA_mean": float(np.mean(sens_A[topA])), "sens_topB_mean": float(np.mean(sens_B[topB])),
        "block": blk, "random_block_total_mean": float(np.mean(rand_block)), "random_block_p95": float(np.percentile(rand_block, 95)),
        "phase": phase, "phase_targets": phase_targets,
    }


def main():
    with Pool(8) as pool:
        results = dict(pool.map(run_seed, SEEDS))
    keys = list(range(8601, 8621))
    # aggregate specifically pre-registered directional predictions
    recA_more_when_Ablocked = sum(results[str(s)]["block"]["A"]["recall_A"] > results[str(s)]["block"]["A"]["recall_B"] for s in keys)
    recB_more_when_Bblocked = sum(results[str(s)]["block"]["B"]["recall_B"] > results[str(s)]["block"]["B"]["recall_A"] for s in keys)
    prod_break_A = [results[str(s)]["block"]["A"]["prod1"] + results[str(s)]["block"]["A"]["prod2"] for s in keys]
    prod_break_B = [results[str(s)]["block"]["B"]["prod1"] + results[str(s)]["block"]["B"]["prod2"] for s in keys]
    rand95 = [results[str(s)]["random_block_p95"] for s in keys]
    exceed_A = sum(a > r for a, r in zip(prod_break_A, rand95))
    exceed_B = sum(b > r for b, r in zip(prod_break_B, rand95))
    def med_target(key):
        return float(np.median([results[str(s)]["phase_targets"][key] for s in keys]))
    summary = {
        "n": len(keys),
        "base_median": {k: float(np.median([results[str(s)]["base"][k] for s in keys])) for k in ("prod1", "prod2", "recall_A", "recall_B")},
        "block_recall_directional": {"topA_blocks_recallA_more": recA_more_when_Ablocked, "topB_blocks_recallB_more": recB_more_when_Bblocked},
        "block_prod_total_median": {"A": float(np.median(prod_break_A)), "B": float(np.median(prod_break_B))},
        "random_block_p95_median": float(np.median(rand95)),
        "block_prod_exceeds_random_p95": {"A": exceed_A, "B": exceed_B},
        "phase_targets_median": {k: med_target(k) for k in results[str(keys[0])]["phase_targets"]},
        "phase_target_directional_pass": {
            "A_adv_shift+1_lt_base": sum(results[str(s)]["phase_targets"]["A_adv_to_shift+1"] < results[str(s)]["phase_targets"]["A_adv_to_base"] for s in keys),
            "B_adv_shift+1_lt_base": sum(results[str(s)]["phase_targets"]["B_adv_to_shift+1"] < results[str(s)]["phase_targets"]["B_adv_to_base"] for s in keys),
        },
    }
    out = {"study": "phase_comm_interventions_confirm", "width": 56, "seeds": keys, "summary": summary, "per_seed": results,
           "limits": "20 pre-registered cosine confirmation models; single T0=4, top4 single-coordinate sensitivity proxy, batch256; not proof of mechanism."}
    (HERE / "phase_comm_interventions_confirm_results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
