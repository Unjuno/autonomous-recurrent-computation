"""Memory-capacity simulation v2: cleaner probe + Kronecker transitions.

Fixes from v1: larger sample, stronger ridge, report k=0 sanity check, and
includes Kronecker full-rank structured transitions (k=1..3 terms) to test
whether they preserve linear state memory like dense orthogonal W.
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
P, Q = 16, 32
VOCAB = 256
T = 3000
TRAIN_N = 2200
KMAX = 16
LAM = 5.0


def orth(n, g):
    q, _ = torch.linalg.qr(torch.randn(n, n, generator=g))
    return q


def make(kind, rank=64, terms=1, norm="none", seed=0):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    emb = torch.randn(VOCAB, D, generator=g)
    m = {"kind": kind, "norm": norm, "emb": emb}
    if kind == "dense":
        m["W"] = orth(D, g)
    elif kind in ("lowrank", "bottleneck"):
        q = orth(D, g)
        U, S, Vt = torch.linalg.svd(q)
        m["A"] = U[:, :rank]
        m["B"] = Vt[:rank, :]
    elif kind == "kron":
        m["As"], m["Bs"] = [], []
        s = 1.0 / math.sqrt(terms)
        for _ in range(terms):
            m["As"].append(orth(P, g) * s)
            m["Bs"].append(orth(Q, g) * s)
    return m


def apply_transition(m, z):
    k = m["kind"]
    if k == "dense":
        return z @ m["W"].T
    if k == "lowrank":
        return (z @ m["B"].T) @ m["A"].T
    if k == "bottleneck":
        return F.gelu(z @ m["B"].T) @ m["A"].T
    if k == "kron":
        H = z.view(-1, P, Q)
        out = None
        for A, B in zip(m["As"], m["Bs"]):
            y = torch.matmul(torch.matmul(A, H), B.transpose(0, 1))
            out = y if out is None else out + y
        return out.reshape(-1, P * Q)
    raise ValueError(k)


def run_states(m, tokens, inner=2):
    h = torch.zeros(D)
    u = torch.zeros(D)
    u[0] = 1.0
    hs = []
    for tok in tokens.tolist():
        h = h + m["emb"][tok]
        bit = 0.0
        for _ in range(inner):
            z = apply_transition(m, h.unsqueeze(0)).squeeze(0)
            z = z + bit * u
            if m["norm"] == "rms":
                z = z * torch.rsqrt(z.pow(2).mean() + 1e-5)
            h = F.gelu(z)
            bit = float((h[12] - h[13]) / math.sqrt(2.0))
        hs.append(h)
    return torch.stack(hs, 0)


def probe(H, tokens):
    n = len(tokens)
    Htr = H[KMAX:TRAIN_N]
    Hte = H[TRAIN_N + KMAX:n]
    mu = Htr.mean(0, keepdim=True)
    sd = Htr.std(0, keepdim=True) + 1e-5
    Htr = (Htr - mu) / sd
    Hte = (Hte - mu) / sd
    L = torch.linalg.cholesky(Htr.T @ Htr + LAM * torch.eye(D))
    A = torch.cholesky_solve(Htr.T, L)
    by = {}
    accs = []
    for k in range(0, KMAX + 1):
        ytr_tok = tokens[KMAX - k:TRAIN_N - k]
        yte = tokens[TRAIN_N + KMAX - k:n - k]
        coef = A @ F.one_hot(ytr_tok, VOCAB).float()
        pred = Hte @ coef
        acc = float((pred.argmax(1) == yte).float().mean())
        by[str(k)] = acc
        if k >= 1:
            accs.append(acc)
    return {"acc_by_delay": by, "mean_acc_k1_16": float(sum(accs) / len(accs)),
            "acc_k1": by["1"], "acc_k2": by["2"], "acc_k4": by["4"],
            "acc_k8": by["8"], "acc_k16": by["16"]}


def main():
    torch.set_num_threads(2)
    g = torch.Generator().manual_seed(123)
    tokens = torch.randint(0, VOCAB, (T,), generator=g)
    configs = [
        ("dense_none", dict(kind="dense")),
        ("dense_rms", dict(kind="dense", norm="rms")),
        ("lowrank_r64_none", dict(kind="lowrank", rank=64)),
        ("lowrank_r128_none", dict(kind="lowrank", rank=128)),
        ("lowrank_r128_rms", dict(kind="lowrank", rank=128, norm="rms")),
        ("kron_k1_none", dict(kind="kron", terms=1)),
        ("kron_k1_rms", dict(kind="kron", terms=1, norm="rms")),
        ("kron_k2_rms", dict(kind="kron", terms=2, norm="rms")),
        ("kron_k3_rms", dict(kind="kron", terms=3, norm="rms")),
        ("bottleneck_r64_rms", dict(kind="bottleneck", rank=64, norm="rms")),
    ]
    out = {"study": "memory_capacity_sim_v2", "D": D, "factors": [P, Q], "T": T,
           "train_n": TRAIN_N, "KMAX": KMAX, "ridge_lambda": LAM, "configs": {}}
    for name, kw in configs:
        m = make(seed=0, **kw)
        H = run_states(m, tokens)
        rms = float(H.pow(2).mean().sqrt())
        res = probe(H, tokens)
        res["state_rms"] = rms
        out["configs"][name] = res
        print(f"{name}: state_rms={rms:.3f} acc_k1={res['acc_k1']:.3f} "
              f"mean_acc={res['mean_acc_k1_16']:.4f} "
              f"acc={ {k: round(v,3) for k,v in res['acc_by_delay'].items() if k in ('0','1','2','4','8','16')} }",
              flush=True)
    (RESULTS / "memory_capacity_sim_v2.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
