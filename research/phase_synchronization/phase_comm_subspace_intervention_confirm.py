"""PS03 confirmation: distributed-subspace intervention on 20 pre-registered cosine models.

Same protocol as phase_comm_subspace_intervention.py applied to
phase_comm_confirm_cos_weights.npz seeds 8601-8620: ridge probes h4->A/B,
orthogonalized A/B-special rank-4 subspaces, donor A/B shifted-by-one swap,
h5 phase-shift substitution, random rank-4 subspace control.
"""
from __future__ import annotations
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import json
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from phase_comm_learning import draw, T_PRODUCT1, T_RECALL_A, T_RECALL_B, T_PRODUCT2, HORIZON  # noqa: E402
from phase_comm_subspace_intervention import T0, states_roll, continue_out  # noqa: E402

SEEDS = list(range(8601, 8621))


def run_seed(seed):
    z = np.load(HERE / "phase_comm_confirm_cos_weights.npz")
    w = z[f"w56_s{seed}"]
    rng = np.random.default_rng(20261229 + seed)
    sp = draw(seed, 56)
    x_tr, A_tr, B_tr = sp["train"]
    var_cols = np.ones(HORIZON)
    for cols, arr in ((T_PRODUCT1, A_tr * B_tr), (T_RECALL_A, A_tr), (T_RECALL_B, B_tr), (T_PRODUCT2, A_tr * B_tr)):
        for k, c in enumerate(cols):
            v = float(np.var(arr[:, k]))
            var_cols[c] = v if v > 0 else 1.0
    cal = draw(seed + 99999, 56)
    xc, Ac, Bc = cal["train"][0][:2048], cal["train"][1][:2048], cal["train"][2][:2048]
    hs, _ = states_roll(w, xc, HORIZON)
    h4 = hs[T0 - 1]
    lam = 1e-2
    H = np.hstack([h4, np.ones((len(h4), 1))])
    reg = lam * np.eye(H.shape[1])
    WA = np.linalg.solve(H.T @ H + reg, H.T @ Ac)
    WB = np.linalg.solve(H.T @ H + reg, H.T @ Bc)
    Ua, sa, _ = np.linalg.svd(WA[:56], full_matrices=False)
    Ub, sb, _ = np.linalg.svd(WB[:56], full_matrices=False)
    r = 4
    Ua = Ua[:, :r]; Ub = Ub[:, :r]
    Ua_s = Ua - Ub @ (Ub.T @ Ua)
    Ua_s, _ = np.linalg.qr(Ua_s)
    P_A = Ua_s @ Ua_s.T
    Ub_s = Ub - Ua @ (Ua.T @ Ub)
    Ub_s, _ = np.linalg.qr(Ub_s)
    P_B = Ub_s @ Ub_s.T
    x_te, A_te, B_te = sp["test"]
    n = 256
    A, B = A_te[:n], B_te[:n]
    xt = x_te[:n].copy()
    Ad = np.roll(A, 1, axis=1); Bd = np.roll(B, 1, axis=1)
    x_dA = xt.copy(); x_dA[:, 0:4] = Ad
    x_dB = xt.copy(); x_dB[:, 4:8] = Bd
    hsR, _ = states_roll(w, xt, HORIZON)
    hsDA, _ = states_roll(w, x_dA, HORIZON)
    hsDB, _ = states_roll(w, x_dB, HORIZON)
    h4R, h4DA, h4DB = hsR[T0 - 1], hsDA[T0 - 1], hsDB[T0 - 1]

    def build_out(hstate_at4):
        after = continue_out(w, hstate_at4, HORIZON - T0)
        full = np.zeros((n, HORIZON))
        full[:, T0:] = after
        return full

    def eval_full(out, A_, B_):
        vals = []
        for cols, tgt_kind in ((T_PRODUCT1, "p"), (T_RECALL_A, "a"), (T_RECALL_B, "b"), (T_PRODUCT2, "p")):
            for k, c in enumerate(cols):
                if c < T0:
                    continue
                if tgt_kind == "p":
                    tgt = A_[:, k] * B_[:, k]
                elif tgt_kind == "a":
                    tgt = A_[:, k]
                else:
                    tgt = B_[:, k]
                vals.append(float(np.mean((out[:, c] - tgt) ** 2)) / float(var_cols[c]))
        return float(np.mean(vals))

    out_R = build_out(h4R)
    res = {"probe_A_top_singular": [float(x) for x in sa[:4]], "probe_B_top_singular": [float(x) for x in sb[:4]]}
    res["recipient_to_recipient"] = eval_full(out_R, A, B)
    res["recipient_to_donorA"] = eval_full(out_R, Ad, B)
    h_mixA = h4R + (h4DA - h4R) @ P_A.T
    out_mixA = build_out(h_mixA)
    res["A_subspace_swap_to_recipient"] = eval_full(out_mixA, A, B)
    res["A_subspace_swap_to_donorA"] = eval_full(out_mixA, Ad, B)
    h_mixB = h4R + (h4DB - h4R) @ P_B.T
    out_mixB = build_out(h_mixB)
    res["B_subspace_swap_to_recipient"] = eval_full(out_mixB, A, B)
    res["B_subspace_swap_to_donorB"] = eval_full(out_mixB, A, Bd)
    h5R = hsR[T0]
    h_phaseA = h4R + (h5R - h4R) @ P_A.T
    out_phaseA = build_out(h_phaseA)
    res["A_subspace_shift_to_recipient"] = eval_full(out_phaseA, A, B)
    res["A_subspace_shift_to_shift+1_pairing"] = eval_full(out_phaseA, Ad, B)
    rnd = []
    for _ in range(20):
        Q, _ = np.linalg.qr(rng.normal(size=(56, 4)))
        P = Q @ Q.T
        hm = h4R + (h4DA - h4R) @ P.T
        rnd.append(eval_full(build_out(hm), A, B))
    res["random_subspace_swap_to_recipient_mean"] = float(np.mean(rnd))
    res["random_subspace_swap_p05"] = float(np.percentile(rnd, 5))
    return str(seed), res


def main():
    with Pool(8) as pool:
        out_res = dict(pool.map(run_seed, SEEDS))
    ks = [str(s) for s in SEEDS]
    med = lambda k: float(np.median([out_res[s][k] for s in ks]))
    summary = {
        "n": len(SEEDS),
        "medians": {k: med(k) for k in [
            "recipient_to_recipient", "recipient_to_donorA",
            "A_subspace_swap_to_recipient", "A_subspace_swap_to_donorA",
            "B_subspace_swap_to_recipient", "B_subspace_swap_to_donorB",
            "A_subspace_shift_to_recipient", "A_subspace_shift_to_shift+1_pairing",
            "random_subspace_swap_to_recipient_mean", "random_subspace_swap_p05"]},
        "directional_counts": {
            "donorA_transfer_lt_recipient": sum(out_res[s]["A_subspace_swap_to_donorA"] < out_res[s]["A_subspace_swap_to_recipient"] for s in ks),
            "donorB_transfer_lt_recipient": sum(out_res[s]["B_subspace_swap_to_donorB"] < out_res[s]["B_subspace_swap_to_recipient"] for s in ks),
            "shift_beats_recipient": sum(out_res[s]["A_subspace_shift_to_shift+1_pairing"] < out_res[s]["A_subspace_shift_to_recipient"] for s in ks),
        },
    }
    out = {"study": "phase_comm_subspace_intervention_confirm", "width": 56, "seeds": SEEDS,
           "summary": summary, "per_seed": out_res,
           "limits": "20 pre-registered cosine models; ridge lam1e-2, rank4, 20 random subspace draws, T0=4, batch256; not proof of mechanism."}
    (HERE / "phase_comm_subspace_intervention_confirm_results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
