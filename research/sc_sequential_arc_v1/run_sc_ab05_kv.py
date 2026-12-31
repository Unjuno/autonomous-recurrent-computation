"""SC-AB05 extended pilot: key-value associative retrieval, overwrite, distractors,
repeated keys, and long held-out distractor lengths up to L=1024.

Derived sequential fixed-W/phi/B prestate ARC (NOT Original ARC one-shot):
2D token input channels (ch0 key code, ch1 value code), fixed B[N,2] identity,
width64, central T=4 autonomous steps after sequence, fixed differential readout,
target scalar value. 5 paired seeds, 800 AdamW updates batch128.
Distractor task trains on K in {2,4,8} random distractors and evaluates held-out
K yielding sequence lengths 5,11,33,64,256,1024.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_sc_pilot import fast_phi, SQRT2  # noqa: E402

torch.set_num_threads(1)
KEYS = np.array([-0.3, -0.1, 0.1, 0.3], dtype=np.float32)
T_AUTO = 4
TASKS = ("assoc2", "assoc3", "overwrite2", "distractor")
DISTRACTOR_KS_TRAIN = (2, 4, 8)
DISTRACTOR_KS_EVAL = (2, 8, 30, 61, 253, 1021)


class SeqKVARC(nn.Module):
    def __init__(self, width, init_seed, device):
        super().__init__()
        self.N = width
        g = torch.Generator(device="cpu")
        g.manual_seed(int(init_seed))
        self.W = nn.Parameter(torch.randn(width, width, generator=g) / math.sqrt(width))
        B = torch.zeros(width, 2)
        B[0, 0] = 1.0
        B[1, 1] = 1.0
        self.register_buffer("B", B)
        self.to(device)

    def forward(self, tokens):
        # tokens (B,L,2)
        Bsz = tokens.shape[0]
        h = torch.zeros(Bsz, self.N, device=tokens.device)
        for t in range(tokens.shape[1]):
            bx = tokens[:, t, :] @ self.B.T
            h = fast_phi((h + bx) @ self.W.T)
        for _ in range(T_AUTO):
            h = fast_phi(h @ self.W.T)
        return (h[:, 12] - h[:, 13]) / SQRT2


def gen_task(task, seed, n, rng, K=None):
    rng = rng
    if task == "assoc2":
        P = 2; L = 2 * P + 1
        ki = np.stack([rng.choice(4, size=P, replace=False) for _ in range(n)])
        vals = rng.uniform(-0.4, 0.4, (n, P)).astype(np.float32)
        qidx = rng.integers(0, P, size=n)
        tok = np.zeros((n, L, 2), dtype=np.float32)
        for i in range(n):
            for p in range(P):
                tok[i, 2 * p, 0] = KEYS[ki[i, p]]
                tok[i, 2 * p + 1, 1] = vals[i, p]
            qi = ki[i, qidx[i]]
            tok[i, 2 * P, 0] = KEYS[qi]
        y = vals[np.arange(n), qidx].astype(np.float32)
        return tok, y
    if task == "assoc3":
        P = 3; L = 2 * P + 1
        ki = np.stack([rng.choice(4, size=P, replace=False) for _ in range(n)])
        vals = rng.uniform(-0.4, 0.4, (n, P)).astype(np.float32)
        qidx = rng.integers(0, P, size=n)
        tok = np.zeros((n, L, 2), dtype=np.float32)
        for i in range(n):
            for p in range(P):
                tok[i, 2 * p, 0] = KEYS[ki[i, p]]
                tok[i, 2 * p + 1, 1] = vals[i, p]
            tok[i, 2 * P, 0] = KEYS[ki[i, qidx[i]]]
        y = vals[np.arange(n), qidx].astype(np.float32)
        return tok, y
    if task == "overwrite2":
        L = 9
        k0, k1 = KEYS[0], KEYS[1]
        vals = rng.uniform(-0.4, 0.4, (n, 4)).astype(np.float32)
        q = rng.integers(0, 2, size=n)
        tok = np.zeros((n, L, 2), dtype=np.float32)
        tok[:, 0, 0] = k0; tok[:, 1, 1] = vals[:, 0]
        tok[:, 2, 0] = k1; tok[:, 3, 1] = vals[:, 1]
        tok[:, 4, 0] = k0; tok[:, 5, 1] = vals[:, 2]
        tok[:, 6, 0] = k1; tok[:, 7, 1] = vals[:, 3]
        tok[:, 8, 0] = np.where(q == 0, k0, k1)
        y = np.where(q == 0, vals[:, 2], vals[:, 3]).astype(np.float32)
        return tok, y
    if task == "distractor":
        if K is None:
            raise ValueError("K required")
        L = K + 3
        k0 = KEYS[0]
        v0 = rng.uniform(-0.4, 0.4, n).astype(np.float32)
        tok = np.zeros((n, L, 2), dtype=np.float32)
        tok[:, 0, 0] = k0
        tok[:, 1, 1] = v0
        if K > 0:
            tok[:, 2:2 + K, 1] = rng.uniform(-0.4, 0.4, (n, K)).astype(np.float32)
        tok[:, 2 + K, 0] = k0
        return tok, v0
    raise ValueError(task)


def eval_arrays(model, tok, y, invvar, device):
    xt = torch.from_numpy(tok).to(device)
    yt = torch.from_numpy(y).to(device)
    with torch.no_grad():
        p = model(xt)
        raw = float(((p - yt) ** 2).mean().item())
    return raw * invvar, raw


def train_task(task, seed, updates, batch, device):
    rng_data = np.random.default_rng(61000 + seed * 101 + TASKS.index(task) * 1000)
    if task == "distractor":
        train_sets = {K: gen_task(task, seed, 2048, rng_data, K=K)
                      for K in DISTRACTOR_KS_TRAIN}
        train_sets = {K: (torch.from_numpy(tok).to(device), torch.from_numpy(y).to(device))
                      for K, (tok, y) in train_sets.items()}
        # normalization variance from pooled K=2 set target distribution
        var = torch.cat([v[1] for v in train_sets.values()]).var(unbiased=False).clamp_min(1e-8)
        invvar_t = 1.0 / var
        model = SeqKVARC(64, 9000 + seed, device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
        rng_b = np.random.default_rng(seed + 2000)
        t0 = time.perf_counter()
        for step in range(updates):
            K = DISTRACTOR_KS_TRAIN[int(rng_b.integers(0, len(DISTRACTOR_KS_TRAIN)))]
            tok_all, y_all = train_sets[K]
            idx = torch.from_numpy(rng_b.integers(0, len(y_all), size=batch)).to(device)
            p = model(tok_all[idx])
            loss = (((p - y_all[idx]) ** 2) * invvar_t).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            frac = step / max(1, updates - 1)
            lr = 3e-4 + (3e-3 - 3e-4) * 0.5 * (1.0 + math.cos(math.pi * frac))
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.step()
        wall = time.perf_counter() - t0
        invvar = float(invvar_t.item())
        val_tok, val_y = gen_task(task, seed, 512, np.random.default_rng(71000 + seed), K=2)
        val_nmse, _ = eval_arrays(model, val_tok, val_y, invvar, device)
        # fixed canonical test at each K; report seen K=2,8 and extrapolated K=30..1021
        out = {
            "variant": "distractor_w64", "task": task, "width": 64, "seed": seed,
            "updates": updates, "batch": batch, "params": 4096,
            "val_nmse_L5": val_nmse,
            "test_nmse_L5": None, "test_nmse_L11": None, "test_nmse_L33": None,
            "test_nmse_L64": None, "test_nmse_L256": None, "test_nmse_L1024": None,
            "train_ks": json.dumps(list(DISTRACTOR_KS_TRAIN)),
            "eval_ks": json.dumps(list(DISTRACTOR_KS_EVAL)),
            "wall_seconds": wall, "device": str(device),
        }
        for K in DISTRACTOR_KS_EVAL:
            L = K + 3
            rng_ev = np.random.default_rng(72000 + K)
            tok, y = gen_task(task, seed, 2048, rng_ev, K=K)
            nmse, raw = eval_arrays(model, tok, y, invvar, device)
            out[f"test_nmse_L{L}"] = nmse
            out[f"test_raw_mse_L{L}"] = raw
        return out
    else:
        tok_tr, y_tr = gen_task(task, seed, 2048, rng_data)
        xtr = torch.from_numpy(tok_tr).to(device)
        ytr = torch.from_numpy(y_tr).to(device)
        var = ytr.var(unbiased=False).clamp_min(1e-8)
        invvar_t = 1.0 / var
        model = SeqKVARC(64, 9000 + seed, device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
        rng_b = np.random.default_rng(seed + 2000)
        bidx = rng_b.integers(0, len(y_tr), size=(updates, batch))
        t0 = time.perf_counter()
        for step in range(updates):
            idx = torch.from_numpy(bidx[step]).to(device)
            p = model(xtr[idx])
            loss = (((p - ytr[idx]) ** 2) * invvar_t).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            frac = step / max(1, updates - 1)
            lr = 3e-4 + (3e-3 - 3e-4) * 0.5 * (1.0 + math.cos(math.pi * frac))
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.step()
        wall = time.perf_counter() - t0
        invvar = float(invvar_t.item())
        val_tok, val_y = gen_task(task, seed, 512, np.random.default_rng(71000 + seed))
        val_nmse, _ = eval_arrays(model, val_tok, val_y, invvar, device)
        te_tok, te_y = gen_task(task, seed, 2048, np.random.default_rng(72000 + seed))
        te_nmse, te_raw = eval_arrays(model, te_tok, te_y, invvar, device)
        return {
            "variant": f"{task}_w64", "task": task, "width": 64, "seed": seed,
            "updates": updates, "batch": batch, "params": 4096,
            "val_nmse_L{te_tok.shape[1]}".format(te_tok=te_tok): val_nmse,
            "test_nmse_L{te_tok.shape[1]}".format(te_tok=te_tok): te_nmse,
            "test_raw_mse_L{te_tok.shape[1]}".format(te_tok=te_tok): te_raw,
            "wall_seconds": wall, "device": str(device),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--updates", type=int, default=800)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(x) for x in args.seeds.split(",")]
    rows = []
    for task in TASKS:
        for seed in seeds:
            row = train_task(task, seed, args.updates, args.batch, device)
            rows.append(row)
            if task == "distractor":
                print(f"distractor s{seed}: L5={row['test_nmse_L5']:.4g} L11={row['test_nmse_L11']:.4g} "
                      f"L64={row['test_nmse_L64']:.4g} L256={row['test_nmse_L256']:.4g} "
                      f"L1024={row['test_nmse_L1024']:.4g} wall={row['wall_seconds']:.1f}s", flush=True)
            else:
                L = next(k for k in row if k.startswith("test_nmse_L"))
                print(f"{task} s{seed}: {L}={row[L]:.4g} wall={row['wall_seconds']:.1f}s", flush=True)
    # Union field names across task row types for CSV.
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with (HERE / f"sc_ab05kv_{args.tag}_runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for task in TASKS:
        rs = [r for r in rows if r["task"] == task]
        v = f"{task}_w64"
        s = {"n": len(rs), "task": task, "width": 64, "params": 4096,
             "updates": args.updates, "batch": args.batch}
        # gather all numeric nmse keys across rows
        keys = sorted({k for r in rs for k in r if k.startswith(("val_nmse", "test_nmse", "test_raw_mse"))})
        for k in keys:
            vals = [float(r[k]) for r in rs]
            s[k + "_mean"] = float(np.mean(vals))
            s[k + "_std"] = float(np.std(vals, ddof=1))
            if k.startswith("test_nmse"):
                s[k + "_pass_count"] = sum(x <= 0.01 for x in vals)
        summary[v] = s
    out = {"study": "sc_sequential_arc_v1_ab05_kv", "tag": args.tag,
           "seeds": seeds, "updates": args.updates, "batch": args.batch,
           "tasks": list(TASKS), "summary": summary}
    (HERE / f"sc_ab05kv_{args.tag}_summary.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
