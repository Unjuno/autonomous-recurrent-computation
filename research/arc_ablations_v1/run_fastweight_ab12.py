"""AB-12 fast weights: additive vs delta vs implicit ARC on overwrite/interference.

Analytic memory rules update a d=8 vector w from scalar keys/values:
  additive: w <- w + v k
  delta:    w <- w + (v - w.k) k
Implicit ARC is a derived streaming-input recurrent variant (NOT Original ARC):
  h_t = phi(W h_{t-1} + B x_t), x_t=[key (d), value (1)];
  after 12 writes, a query key step is applied and a fixed differential readout
  predicts the recalled value. It is trained on the same mixed task trials with
  BPTT and AdamW, 5 paired seeds. Fast-weight rules need no training.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from run_ablations import activation_fn

HERE = Path(__file__).resolve().parent
torch.set_num_threads(1)
SQRT2 = math.sqrt(2.0)
D = 8
T = 12
CONDS = ("unique", "overwrite", "interference")


def gen_condition(cond, seed, n):
    rng = np.random.default_rng(60000 + seed * 97 + CONDS.index(cond) * 10007)
    if cond == "unique":
        keys = rng.standard_normal((n, T, D)).astype(np.float32)
        keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
        vals = rng.choice([-1.0, 1.0], size=(n, T)).astype(np.float32)
        q_idx = rng.integers(0, T, size=n)
        qkeys = keys[np.arange(n), q_idx]
        targets = vals[np.arange(n), q_idx]
    elif cond == "overwrite":
        base = rng.standard_normal((n, 4, D)).astype(np.float32)
        base /= np.linalg.norm(base, axis=-1, keepdims=True)
        keys = base[:, np.arange(T) % 4, :].copy()
        vals = rng.choice([-1.0, 1.0], size=(n, T)).astype(np.float32)
        qb = rng.integers(0, 4, size=n)
        qkeys = base[np.arange(n), qb]
        # base key j is last written at t=j+8 (three rounds of 4)
        targets = vals[np.arange(n), qb + 8]
    elif cond == "interference":
        mem = rng.standard_normal((n, 4, D)).astype(np.float32)
        mem /= np.linalg.norm(mem, axis=-1, keepdims=True)
        dist = rng.standard_normal((n, 8, D)).astype(np.float32)
        dist /= np.linalg.norm(dist, axis=-1, keepdims=True)
        keys = np.concatenate([mem, dist], axis=1).astype(np.float32)
        vals = rng.choice([-1.0, 1.0], size=(n, T)).astype(np.float32)
        qb = rng.integers(0, 4, size=n)
        qkeys = mem[np.arange(n), qb]
        targets = vals[np.arange(n), qb]
    else:
        raise ValueError(cond)
    return keys, vals, qkeys.astype(np.float32), targets.astype(np.float32)


def eval_fast_rule(rule, keys, vals, qkeys, targets, eta=1.0):
    n = len(keys)
    w = np.zeros((n, D), dtype=np.float32)
    for t in range(T):
        k = keys[:, t, :]
        v = vals[:, t]
        if rule == "additive":
            w = w + eta * v[:, None] * k
        elif rule == "delta":
            pred = np.sum(w * k, axis=1)
            w = w + eta * (v - pred)[:, None] * k
        else:
            raise ValueError(rule)
    pred = np.sum(w * qkeys, axis=1)
    mse = float(np.mean((pred - targets) ** 2))
    acc = float(np.mean((pred > 0) == (targets > 0)))
    return mse, acc, float(np.max(np.abs(pred - targets)))


class ImplicitARC(nn.Module):
    def __init__(self, width=64, in_dim=D + 1, seed=0, device="cuda"):
        super().__init__()
        g = torch.Generator(device="cpu")
        g.manual_seed(9000 + seed)
        self.N = width
        W = torch.randn(width, width, generator=g) / math.sqrt(width)
        self.W = nn.Parameter(W)
        B = torch.randn(width, in_dim, generator=g) * (0.5 / math.sqrt(in_dim))
        self.B = nn.Parameter(B)
        self.act = activation_fn("phi")
        self.to(device)

    def forward(self, keys, vals, qkeys):
        # keys (B,T,D), vals (B,T), qkeys (B,D)
        h = torch.zeros(len(keys), self.N, device=keys.device)
        for t in range(T):
            x = torch.cat([keys[:, t, :], vals[:, t, None]], dim=1)
            h = self.act(h @ self.W.T + x @ self.B.T)
        xq = torch.cat([qkeys, torch.zeros(len(qkeys), 1, device=keys.device)], dim=1)
        h = self.act(h @ self.W.T + xq @ self.B.T)
        return (h[:, 12] - h[:, 13]) / SQRT2

    def mac_per_trial(self):
        return (T + 1) * (self.N * self.N + self.N * (D + 1))


def to_torch(arr, device):
    return torch.from_numpy(arr).to(device)


def eval_implicit(model, data, device):
    keys, vals, qkeys, targets = data
    with torch.no_grad():
        pred = model(to_torch(keys, device), to_torch(vals, device), to_torch(qkeys, device))
        tgt = to_torch(targets, device)
        mse = float(((pred - tgt) ** 2).mean().item())
        acc = float(((pred > 0) == (tgt > 0)).float().mean().item())
        maxerr = float((pred - tgt).abs().max().item())
    return mse, acc, maxerr


def train_implicit(seed, updates, batch, device):
    data = {}
    for split, n in (("train", 512), ("val", 128), ("test", 256)):
        data[split] = {c: gen_condition(c, seed, n) for c in CONDS}

    def stack_split(split):
        ks, vs, qs, ts = [], [], [], []
        for c in CONDS:
            k, v, q, t = data[split][c]
            ks.append(k); vs.append(v); qs.append(q); ts.append(t)
        return (np.concatenate(ks), np.concatenate(vs), np.concatenate(qs), np.concatenate(ts))

    tr = stack_split("train")
    tr_k = to_torch(tr[0], device); tr_v = to_torch(tr[1], device)
    tr_q = to_torch(tr[2], device); tr_t = to_torch(tr[3], device)
    model = ImplicitARC(width=64, seed=seed, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    rng = np.random.default_rng(seed + 3000)
    bidx = rng.integers(0, len(tr[0]), size=(updates, batch))
    t0 = time.perf_counter()
    for step in range(updates):
        idx = bidx[step]
        pred = model(tr_k[idx], tr_v[idx], tr_q[idx])
        loss = ((pred - tr_t[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        frac = step / max(1, updates - 1)
        lr = 3e-4 + (3e-3 - 3e-4) * 0.5 * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.step()
    wall = time.perf_counter() - t0
    rows = []
    for c in CONDS:
        vmse, vacc, vmax = eval_implicit(model, data["val"][c], device)
        tmse, tacc, tmax = eval_implicit(model, data["test"][c], device)
        rows.append({
            "rule": "implicit_arc_streaming", "condition": c, "seed": seed,
            "val_mse": vmse, "val_sign_acc": vacc,
            "test_mse": tmse, "test_sign_acc": tacc, "test_max_abs_error": tmax,
            "params": int(sum(p.numel() for p in model.parameters())),
            "mac_per_trial": int(model.mac_per_trial()),
            "wall_seconds": wall, "note": "derived streaming-input recurrent model with extra B, NOT Original ARC",
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--updates", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(x) for x in args.seeds.split(",")]
    rows = []
    for seed in seeds:
        for condition in CONDS:
            keys, vals, qkeys, targets = gen_condition(condition, seed, 256)
            for rule in ("additive", "delta"):
                mse, acc, maxerr = eval_fast_rule(rule, keys, vals, qkeys, targets)
                rows.append({
                    "rule": rule, "condition": condition, "seed": seed,
                    "val_mse": "", "val_sign_acc": "",
                    "test_mse": mse, "test_sign_acc": acc, "test_max_abs_error": maxerr,
                    "params": D,
                    "mac_per_trial": (2 if rule == "additive" else 3) * D * T + D,
                    "wall_seconds": 0.0, "note": "closed-form fast-weight memory, state=8 floats",
                })
        rows.extend(train_implicit(seed, args.updates, args.batch, device))
        print(f"seed {seed} done", flush=True)

    with (HERE / f"ab12_fastweight_{args.tag}_runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for rule in ("additive", "delta", "implicit_arc_streaming"):
        summary[rule] = {}
        for condition in CONDS:
            rs = [r for r in rows if r["rule"] == rule and r["condition"] == condition]
            summary[rule][condition] = {
                "n": len(rs),
                "test_mse_mean": float(np.mean([float(r["test_mse"]) for r in rs])),
                "test_mse_std": float(np.std([float(r["test_mse"]) for r in rs], ddof=1)),
                "test_sign_acc_mean": float(np.mean([float(r["test_sign_acc"]) for r in rs])),
                "test_sign_acc_std": float(np.std([float(r["test_sign_acc"]) for r in rs], ddof=1)),
                "params": rs[0]["params"], "mac_per_trial": rs[0]["mac_per_trial"],
            }
    out = {"study": "arc_ablations_v1_ab12", "tag": args.tag, "seeds": seeds,
           "updates": args.updates, "batch": args.batch, "summary": summary}
    (HERE / f"ab12_fastweight_{args.tag}_summary.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
