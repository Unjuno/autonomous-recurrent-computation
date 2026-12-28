"""Low-cost simulation: linear memory capacity of the step-LM recurrence state.

Random frozen weights (same initialization scheme as ArchStepLM), uniform random
byte sequence; measure how much past-token information is linearly decodable
from state h_t (ridge probe on held-out segment) for dense / low-rank / bottleneck
/ RMSNorm variants.  This isolates architectural state capacity from training.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

D = 512
VOCAB = 256
T = 1500
TRAIN_N = 1000
KMAX = 32
LAM = 1e-2


def make_model(kind, rank=64, norm="none", seed=0):
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    emb = torch.randn(VOCAB, D, generator=g)
    if kind == "dense":
        W, _ = torch.linalg.qr(torch.randn(D, D, generator=g))
        return dict(kind=kind, W=W, emb=emb, norm=norm)
    q, _ = torch.linalg.qr(torch.randn(D, D, generator=g))
    U, S, Vt = torch.linalg.svd(q)
    A = U[:, :rank]
    B = Vt[:rank, :]
    if kind == "lowrank":
        return dict(kind=kind, A=A, B=B, emb=emb, norm=norm)
    if kind == "identity_lowrank":
        return dict(kind=kind, A=A * 0.1, B=B * 0.1, a=1.0, emb=emb, norm=norm)
    if kind == "bottleneck":
        return dict(kind=kind, A=A, B=B, emb=emb, norm=norm)
    raise ValueError(kind)


def run_states(m, tokens, inner=2):
    h = torch.zeros(D)
    u = torch.zeros(D)
    u[0] = 1.0
    Hs = []
    x = torch.eye(D)  # not used
    for tok in tokens.tolist():
        h = h + m["emb"][tok]
        bit = 0.0
        for _ in range(inner):
            if m["kind"] == "dense":
                z = h @ m["W"].T
            elif m["kind"] == "lowrank":
                z = (h @ m["B"].T) @ m["A"].T
            elif m["kind"] == "identity_lowrank":
                z = (h @ m["B"].T) @ m["A"].T + m["a"] * h
            else:  # bottleneck
                z = F.gelu(h @ m["B"].T) @ m["A"].T
            z = z + bit * u
            if m["norm"] == "rms":
                z = z * torch.rsqrt(z.pow(2).mean() + 1e-5)
            h = F.gelu(z)
            bit = float((h[12] - h[13]) / math.sqrt(2.0))
        Hs.append(h)
    return torch.stack(Hs, dim=0)


def memory_capacity(H, tokens):
    # H: T x D, tokens: T. Use states t in [KMAX, TRAIN_N) for train probes and
    # t in [TRAIN_N+KMAX, T) for test, so every delay k has the same sample set.
    n = len(tokens)
    Htr = H[KMAX:TRAIN_N]
    Hte = H[TRAIN_N + KMAX:n]
    mu = Htr.mean(dim=0, keepdim=True)
    sd = Htr.std(dim=0, keepdim=True) + 1e-5
    Htr = (Htr - mu) / sd
    Hte = (Hte - mu) / sd
    XtX = Htr.T @ Htr + LAM * torch.eye(D)
    L = torch.linalg.cholesky(XtX)
    A = torch.cholesky_solve(Htr.T, L)  # D x n_train
    results = {}
    R2s = []
    accs = []
    n_train = TRAIN_N - KMAX
    n_test = n - (TRAIN_N + KMAX)
    for k in range(1, KMAX + 1):
        ytr_tok = tokens[KMAX - k:TRAIN_N - k]
        yte = tokens[TRAIN_N + KMAX - k:n - k]
        assert len(ytr_tok) == n_train and len(yte) == n_test
        ytr = F.one_hot(ytr_tok, VOCAB).float()
        coef = A @ ytr          # D x VOCAB
        pred_te = Hte @ coef
        sse = ((pred_te - F.one_hot(yte, VOCAB).float()) ** 2).sum()
        mean_y = (1.0 / VOCAB)
        sst = ((1.0 - mean_y) ** 2 + (VOCAB - 1) * mean_y ** 2) * len(yte)
        r2 = float(1.0 - sse / sst)
        acc = float((pred_te.argmax(dim=1) == yte).float().mean())
        R2s.append(r2)
        accs.append(acc)
        if k in (1, 2, 4, 8, 16, 32):
            results[str(k)] = {"r2": r2, "acc": acc}
    return {"capacity_r2_sum": float(sum(R2s)), "mean_acc_k1_32": float(sum(accs) / len(accs)),
            "by_delay": results}


def main():
    torch.set_num_threads(2)
    g = torch.Generator().manual_seed(123)
    tokens = torch.randint(0, VOCAB, (T,), generator=g)
    configs = [
        ("dense", "none"),
        ("dense", "rms"),
        ("lowrank_r32", "none"),
        ("lowrank_r64", "none"),
        ("lowrank_r128", "none"),
        ("lowrank_r256", "none"),
        ("lowrank_r64", "rms"),
        ("lowrank_r128", "rms"),
        ("identity_lowrank_r64", "none"),
        ("bottleneck_r64", "none"),
        ("bottleneck_r128", "none"),
        ("bottleneck_r64", "rms"),
    ]
    out = {"study": "memory_capacity_sim_v1", "D": D, "T": T, "train_n": TRAIN_N,
           "inner": 2, "vocab": VOCAB, "ridge_lambda": LAM, "configs": {}}
    for name, norm in configs:
        if name == "dense":
            kind, rank = "dense", 0
        elif name.startswith("identity_lowrank"):
            kind, rank = "identity_lowrank", int(name.split("r")[-1])
        elif name.startswith("bottleneck"):
            kind, rank = "bottleneck", int(name.split("r")[-1])
        else:
            kind, rank = "lowrank", int(name.split("r")[-1])
        m = make_model(kind, rank=rank, norm=norm, seed=0)
        H = run_states(m, tokens)
        state_rms = float(H.pow(2).mean().sqrt())
        res = memory_capacity(H, tokens)
        res["state_rms"] = state_rms
        out["configs"][name + "_" + norm] = res
        print(f"{name}_{norm}: cap_sum={res['capacity_r2_sum']:.3f} "
              f"acc={res['mean_acc_k1_32']:.4f} state_rms={state_rms:.2f} "
              f"delays={ {k: round(v['r2'],3) for k,v in res['by_delay'].items()} }", flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "memory_capacity_sim_v1.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
