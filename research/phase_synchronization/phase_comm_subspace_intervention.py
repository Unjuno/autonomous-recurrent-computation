"""Improved phase-sync intervention using distributed linear subspaces (ridge probes).

On trained cosine w56 models (seeds 8501-8505), at state h4:
- fit ridge linear probes h4 -> initial A (4 values), h4 -> initial B;
- construct A-special and B-special subspaces (rank 4, with overlap removed);
- swap A-special subspace component from a donor trajectory (A cyclically shifted,
  B fixed) into the recipient, and evaluate whether outputs follow donor A while B
  stays recipient;
- replace A-special component with the same sample's next-step h5 A-component
  (attempted phase shift) and test against base and cyclic-shifted pairings;
- random rank-4 subspace swap control.
"""
from __future__ import annotations
import json
import math
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from arc.core import activation  # noqa: E402
from phase_comm_learning import draw, T_PRODUCT1, T_RECALL_A, T_RECALL_B, T_PRODUCT2, HORIZON  # noqa: E402

T0 = 4


def states_roll(w, x, steps):
    h = x.copy(); hs = []
    for _ in range(steps):
        h, _ = activation(h @ w.T); hs.append(h.copy())
    return np.array(hs), h  # hs index t-1 = state h_t


def continue_out(w, h, steps):
    outs = []
    for _ in range(steps):
        h, _ = activation(h @ w.T)
        outs.append((h[:, 12] - h[:, 13]) / 2 ** 0.5)
    return np.array(outs).T


def make_xy(A, B, x_template):
    x = x_template.copy(); x[:, 0:4] = A; x[:, 4:8] = B
    return x


def targets(A, B):
    # outputs at zero-based product/recall columns
    return {"p": (A * B), "a": A, "b": B}


def eval_out(out, A, B, var):
    # out shape (B, 27), columns zero-based
    errs = []
    def add(cols, tgt):
        for k, c in enumerate(cols):
            if c < out.shape[1] and c >= T0:
                errs.append(float(np.mean((out[:, c] - (tgt[:, k] if tgt.ndim > 1 else tgt)) ** 2)) / var[c])
    # flat product targets for both product sets
    for cols in (T_PRODUCT1, T_PRODUCT2):
        for k, c in enumerate(cols):
            if c >= T0:
                errs.append(float(np.mean((out[:, c] - A[:, k] * B[:, k]) ** 2)) / var[c])
    for k, c in enumerate(T_RECALL_A):
        if c >= T0:
            errs.append(float(np.mean((out[:, c] - A[:, k]) ** 2)) / var[c])
    for k, c in enumerate(T_RECALL_B):
        if c >= T0:
            errs.append(float(np.mean((out[:, c] - B[:, k]) ** 2)) / var[c])
    return float(np.mean(errs))


def main():
    z = np.load(HERE / "phase_comm_explore12k_cos_weights.npz")
    seeds = [8501, 8502, 8503, 8504, 8505]
    out_res = {}
    rng = np.random.default_rng(20261229)
    for seed in seeds:
        w = z[f"w56_s{seed}"]
        # training-variance normalization (same data distribution as phase_comm_learning draw)
        sp = draw(seed, 56)
        x_tr, A_tr, B_tr = sp["train"]
        var_cols = np.ones(HORIZON)
        # compute canonical target variance per column (use train pool)
        for cols, arr in ((T_PRODUCT1, A_tr * B_tr), (T_RECALL_A, A_tr), (T_RECALL_B, B_tr), (T_PRODUCT2, A_tr * B_tr)):
            for k, c in enumerate(cols):
                v = float(np.var(arr[:, k]))
                var_cols[c] = v if v > 0 else 1.0
        # fit probes on 4096 new random calibration samples
        cal = draw(seed + 99999, 56)
        xc, Ac, Bc = cal["train"][0][:2048], cal["train"][1][:2048], cal["train"][2][:2048]
        hs, _ = states_roll(w, xc, HORIZON)
        h4 = hs[T0 - 1]  # state at t=4
        lam = 1e-2
        H = np.hstack([h4, np.ones((len(h4), 1))])
        reg = lam * np.eye(H.shape[1])
        WA = np.linalg.solve(H.T @ H + reg, H.T @ Ac)  # (57,4)
        WB = np.linalg.solve(H.T @ H + reg, H.T @ Bc)
        Ua, sa, _ = np.linalg.svd(WA[:56], full_matrices=False)
        Ub, sb, _ = np.linalg.svd(WB[:56], full_matrices=False)
        r = 4
        Ua = Ua[:, :r]; Ub = Ub[:, :r]
        # A-special subspace orthogonalize against B subspace
        Ua_s = Ua - Ub @ (Ub.T @ Ua)
        Ua_s, _ = np.linalg.qr(Ua_s)
        P_A = Ua_s @ Ua_s.T
        Ub_s = Ub - Ua @ (Ua.T @ Ub)
        Ub_s, _ = np.linalg.qr(Ub_s)
        P_B = Ub_s @ Ub_s.T
        # test batch
        x_te, A_te, B_te = sp["test"]
        n = 256
        A, B = A_te[:n], B_te[:n]
        xt = x_te[:n].copy()
        # donor A shifted cyclically by one, same B; donor B shifted, same A
        Ad = np.roll(A, 1, axis=1); Bd = np.roll(B, 1, axis=1)
        x_dA = xt.copy(); x_dA[:, 0:4] = Ad
        x_dB = xt.copy(); x_dB[:, 4:8] = Bd
        hsR, _ = states_roll(w, xt, HORIZON)
        hsDA, _ = states_roll(w, x_dA, HORIZON)
        hsDB, _ = states_roll(w, x_dB, HORIZON)
        h4R, h4DA, h4DB = hsR[T0 - 1], hsDA[T0 - 1], hsDB[T0 - 1]
        base_full = np.hstack([np.zeros((n, T0 - 1)), np.array([[]] * n)]) if False else None
        def build_out(hstate_at4):
            after = continue_out(w, hstate_at4, HORIZON - T0)
            # columns 0..T0-1 unused for eval (eval uses >=T0), set nan/0
            full = np.zeros((n, HORIZON))
            full[:, T0:] = after
            return full
        out_R = build_out(h4R)
        targets_R = {"A": A, "B": B}
        targets_dA = {"A": Ad, "B": B}
        targets_dB = {"A": A, "B": Bd}
        res = {"probe_A_top_singular": [float(x) for x in sa[:4]], "probe_B_top_singular": [float(x) for x in sb[:4]]}
        # baseline errors
        def eval_full(out, A_, B_):
            # convert column variance map into list indexing columns used
            # direct compute mean normalized over required cols >=T0
            vals = []
            for cols, tgt_kind in ((T_PRODUCT1, "p"), (T_RECALL_A, "a"), (T_RECALL_B, "b"), (T_PRODUCT2, "p")):
                for k, c in enumerate(cols):
                    if c < T0: continue
                    if tgt_kind == "p": tgt = A_[:, k] * B_[:, k]
                    elif tgt_kind == "a": tgt = A_[:, k]
                    else: tgt = B_[:, k]
                    vals.append(float(np.mean((out[:, c] - tgt) ** 2)) / float(var_cols[c]))
            return float(np.mean(vals))
        res["recipient_to_recipient"] = eval_full(out_R, A, B)
        res["recipient_to_donorA"] = eval_full(out_R, Ad, B)
        # swap A subspace from donor A
        h_mixA = h4R + (h4DA - h4R) @ P_A.T
        out_mixA = build_out(h_mixA)
        res["A_subspace_swap_to_recipient"] = eval_full(out_mixA, A, B)
        res["A_subspace_swap_to_donorA"] = eval_full(out_mixA, Ad, B)
        # swap B subspace from donor B
        h_mixB = h4R + (h4DB - h4R) @ P_B.T
        out_mixB = build_out(h_mixB)
        res["B_subspace_swap_to_recipient"] = eval_full(out_mixB, A, B)
        res["B_subspace_swap_to_donorB"] = eval_full(out_mixB, A, Bd)
        # attempted phase shift: replace A subspace at h4 with A subspace of h5 (next state of same sample)
        h5R = hsR[T0]  # state h5 (0-based index T0 = after 5 updates)
        h_phaseA = h4R + (h5R - h4R) @ P_A.T
        out_phaseA = build_out(h_phaseA)
        res["A_subspace_shift_to_recipient"] = eval_full(out_phaseA, A, B)
        res["A_subspace_shift_to_shift+1_pairing"] = eval_full(out_phaseA, Ad, B)
        # random rank4 subspace swap control (20 draws)
        rnd = []
        for _ in range(20):
            Q, _ = np.linalg.qr(rng.normal(size=(56, 4)))
            P = Q @ Q.T
            hm = h4R + (h4DA - h4R) @ P.T
            rnd.append(eval_full(build_out(hm), A, B))
        res["random_subspace_swap_to_recipient_mean"] = float(np.mean(rnd))
        res["random_subspace_swap_p05"] = float(np.percentile(rnd, 5))
        out_res[str(seed)] = res
        print(seed, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})
    (HERE / "phase_comm_subspace_intervention_results.json").write_text(json.dumps(out_res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
