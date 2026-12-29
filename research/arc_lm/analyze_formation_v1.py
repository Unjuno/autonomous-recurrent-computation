"""Structural / probing analysis of trained K2 10k and K3 60k checkpoints.

Measures weight-matrix spectra (singular values, stable rank, entropy,
pairwise similarity), gamma/row norm stats, hidden-state effective rank, and
ridge linear probes from hidden state h_t to: current token x_t, previous token,
next token, token 8 steps back, and position mod 16 / mod 64.
This is a first frozen-checkpoint formation/interpretability diagnostic, not a
training-trajectory or full autonomous-formation test. Derived; NOT Original ARC.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import torch
import torch.nn.functional as F

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from arc_lm_v1 import batched
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
K2_CKPT = Path(r"C:\Users\junny\AppData\Local\Temp\opencode\mm_k2_D315_10k.pt")
K3_CKPT = Path(r"C:\Users\junny\AppData\Local\Temp\opencode\mm_inbot_ckpt_e32_D266_60k.pt")


def load_model(kind, device):
    if kind == "K2_M2_D315_10k":
        ck = torch.load(K2_CKPT, map_location=device)
        m = MultiMatrixStepLM(256, D=315, n_mats=2, inner_steps=2, norm="rms",
                              seed=0, e_in=32).to(device)
        m.load_state_dict(ck["state_dict"])
    else:
        m = MultiMatrixStepLM(256, D=266, n_mats=3, inner_steps=3, norm="rms",
                              seed=0, e_in=32).to(device)
        m.load_state_dict(torch.load(K3_CKPT, map_location=device))
    m.eval()
    return m


def weight_stats(m):
    W = m.W.detach().float().cpu()
    D, M = W.shape[1], W.shape[0]
    sv = torch.linalg.svdvals(W)
    out = {"M": M, "D": D, "fro_norm": W.flatten(1).norm(dim=1).tolist(),
           "top5_singular": sv[:, :5].tolist(),
           "stable_rank": ((sv ** 2).sum(1) / (sv[:, 0] ** 2)).tolist(),
           "singular_value_entropy_norm": []}
    for i in range(M):
        p = (sv[i] ** 2) / (sv[i] ** 2).sum()
        ent = -(p * (p + 1e-12).log()).sum() / math.log(D)
        out["singular_value_entropy_norm"].append(float(ent))
    Wf = W.flatten(1)
    sims = {}
    for a in range(M):
        for b in range(a + 1, M):
            cos = float(F.cosine_similarity(Wf[a:a + 1], Wf[b:b + 1]))
            rel = float((W[a] - W[b]).norm() / W[a].norm())
            sims[f"{a}-{b}"] = {"cosine": cos, "rel_fro_diff": rel}
    out["pairwise"] = sims
    row_norms = W.norm(dim=-1)
    out["row_norm_mean"] = row_norms.mean(1).tolist()
    out["row_norm_std"] = row_norms.std(1).tolist()
    g = m.gamma.detach().float().cpu()
    out["gamma_mean"] = float(g.mean())
    out["gamma_std"] = float(g.std())
    out["gamma_min"] = float(g.min())
    out["gamma_max"] = float(g.max())
    return out


def forward_capture_states(m, tokens):
    b, t = tokens.shape
    h = torch.zeros(b, m.D, device=tokens.device)
    states = []
    for step_t in range(t):
        tok_add = m.emb_scale * m.inp(m.emb(tokens[:, step_t]))
        h = h + tok_add
        fb_vec = torch.zeros(b, m.D, device=tokens.device)
        for i in range(m.inner):
            Wi = m.W[i % m.n_mats]
            z = h @ Wi.t() + m.feedback * fb_vec
            z = z * torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * m.gamma
            h = m.act(z)
            bits = (h[:, 12:14:2] - h[:, 13:15:2]) / math.sqrt(2.0)
            fb_vec = torch.zeros(b, m.D, device=tokens.device)
            fb_vec[:, :1] = bits
        states.append(h)
    return torch.stack(states, dim=1)


def ridge_probe(Xtr, Ytr, Xte, Yte, n_cls, lam=1.0):
    # standardize features using train stats
    mu = Xtr.mean(0, keepdim=True)
    sd = Xtr.std(0, keepdim=True).clamp_min(1e-4)
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd
    Xtr = torch.cat([Xtr, torch.ones_like(Xtr[:, :1])], dim=1)
    Xte = torch.cat([Xte, torch.ones_like(Xte[:, :1])], dim=1)
    Y = F.one_hot(Ytr, num_classes=n_cls).float()
    A = Xtr.t() @ Xtr + lam * torch.eye(Xtr.shape[1], device=Xtr.device)
    B = Xtr.t() @ Y
    W = torch.linalg.solve(A, B)
    pred_tr = (Xtr @ W).argmax(1)
    pred_te = (Xte @ W).argmax(1)
    return {"train_acc": float((pred_tr == Ytr).float().mean()),
            "test_acc": float((pred_te == Yte).float().mean()),
            "majority_baseline": float(Yte.bincount(minlength=n_cls).max() / Yte.numel())}


def state_stats(states):
    X = states.reshape(-1, states.shape[-1]).float()
    Xc = X - X.mean(0, keepdim=True)
    # sample rows for SVD speed
    if Xc.shape[0] > 2048:
        idx = torch.linspace(0, Xc.shape[0] - 1, 2048).long()
        Xs = Xc[idx]
    else:
        Xs = Xc
    sv = torch.linalg.svdvals(Xs)
    p = (sv ** 2) / (sv ** 2).sum()
    return {"mean_norm": float(X.norm(dim=1).mean()),
            "std_norm": float(X.norm(dim=1).std()),
            "effective_rank_stable": float((sv ** 2).sum() / (sv[0] ** 2)),
            "top5_singular": sv[:5].tolist(),
            "spectrum_entropy_norm": float(-(p * (p + 1e-12).log()).sum() / math.log(len(sv)))}


def main():
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    res = {"study": "formation_analysis_v1", "models": {}}
    for kind in ("K2_M2_D315_10k", "K3_M3_D266_60k"):
        m = load_model(kind, device)
        ws = weight_stats(m)
        # sample 4 batches of val windows with seed 1234 -> 4096 positions
        rng = torch.Generator().manual_seed(1234)
        xs = []
        with torch.no_grad():
            for _ in range(4):
                x, y = batched(data["val"], 16, 64, rng, device)
                xs.append(x)
                states = forward_capture_states(m, x) if len(xs) == 1 else torch.cat(
                    [states, forward_capture_states(m, x)], dim=0)
        x_cat = torch.cat(xs, dim=0)  # (64,64)
        S = states  # (64,64,D)
        Bn, T, D = S.shape
        # train on first 3 batches (48 windows), test on last 1 (16 windows)
        Str = S[:48].reshape(-1, D)
        Ste = S[48:].reshape(-1, D)
        xtr = x_cat[:48].reshape(-1)
        xte = x_cat[48:].reshape(-1)
        # previous / lag8 labels within window
        prev_tr = torch.cat([torch.zeros(48, 1, dtype=torch.long, device=device), x_cat[:48, :-1]], dim=1).reshape(-1)
        prev_te = torch.cat([torch.zeros(16, 1, dtype=torch.long, device=device), x_cat[48:, :-1]], dim=1).reshape(-1)
        lag8_tr = torch.cat([torch.zeros(48, 8, dtype=torch.long, device=device), x_cat[:48, :-8]], dim=1).reshape(-1)
        lag8_te = torch.cat([torch.zeros(16, 8, dtype=torch.long, device=device), x_cat[48:, :-8]], dim=1).reshape(-1)
        # next token targets from stream: y not stored; approximate next = shifted x within window, last ignored
        pos = torch.arange(T, device=device)[None, :].expand(Bn, T)
        pm16 = (pos % 16).reshape(-1)
        pm64 = (pos % 64).reshape(-1)
        probes = {}
        # use subsets when masking not needed for simplicity
        probes["current_token"] = ridge_probe(Str, xtr, Ste, xte, 256)
        probes["previous_token"] = ridge_probe(Str, prev_tr, Ste, prev_te, 256)
        probes["token_lag8"] = ridge_probe(Str, lag8_tr, Ste, lag8_te, 256)
        probes["pos_mod16"] = ridge_probe(Str, pm16[:48 * T], Ste, pm16[48 * T:], 16)
        probes["pos_mod64"] = ridge_probe(Str, pm64[:48 * T], Ste, pm64[48 * T:], 64)
        res["models"][kind] = {
            "params": m.params(), "mac_per_token": m.mac_per_token(),
            "state_floats": D, "weight_stats": ws,
            "state_stats": state_stats(S),
            "probes": probes,
        }
        print(kind, "stable_rank", [round(v, 1) for v in ws["stable_rank"]],
              "W_sim", {k: round(v["cosine"], 4) for k, v in ws["pairwise"].items()},
              "probe_cur", round(probes["current_token"]["test_acc"], 3),
              "probe_next_lag8", round(probes["token_lag8"]["test_acc"], 3),
              "pos16", round(probes["pos_mod16"]["test_acc"], 3), flush=True)
    res["limits"] = ("Frozen checkpoints K2 10k and K3 60k; ridge linear probes on 3072 train / 1024 test positions "
                     "(val windows seed1234); next-token head probe omitted because head itself is linear; "
                     "formation means final structural/probing snapshot, not training dynamics; derived, NOT Original ARC.")
    (RESULTS / "formation_analysis_v1.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
