"""SC-AB05 focused pilot: memory/order tasks, length and width sweeps, held-out lengths.

Derived sequential fixed-W/phi/prestate sequential ARC (NOT Original ARC
one-shot): scalar tokens u_t~U[-0.4,0.4] at L positions, fixed B=e0, T=4
autonomous steps, fixed differential readout predicting one scalar target.
Tasks: delayed_first (u0 across distractors), last_token (recency control),
pos1 (fixed early position), alternating_order (sum (-1)^t u_t / sqrt(L)),
mean_all (permutation-invariant control). Train at L=8, evaluate seen L=8 and
held-out L=4,16. Widths32/64, paired seeds0..4, 800 AdamW updates batch128.
This is a partial pilot: key-value associative retrieval/overwrite and long
lengths64..1024 remain for a separate study.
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
TASKS = ("delayed_first", "last_token", "pos1", "alternating_order", "mean_all")
T_AUTO = 4
L_TRAIN = 8
LENGTHS = (4, 8, 16)


def targets_for(task, u):
    if task == "delayed_first":
        return u[:, 0].copy()
    if task == "last_token":
        return u[:, -1].copy()
    if task == "pos1":
        return u[:, 1].copy()
    if task == "alternating_order":
        L = u.shape[1]
        signs = np.array([(-1.0) ** t for t in range(L)], dtype=np.float32)
        return (u * signs[None, :]).sum(1) / math.sqrt(L)
    if task == "mean_all":
        return u.mean(1)
    raise ValueError(task)


def gen_tokens(task, seed, split, n, L):
    tid = TASKS.index(task)
    off = {"train": 0, "val": 1000, "test": 2000, "testL16": 3000, "testL4": 4000}[split]
    rng = np.random.default_rng(52000 + seed * 97 + tid * 10000 + off + L)
    u = rng.uniform(-0.4, 0.4, (n, L)).astype(np.float32)
    y = targets_for(task, u)
    return u, y


class SeqLenARC(nn.Module):
    def __init__(self, width, init_seed, device):
        super().__init__()
        self.N = width
        g = torch.Generator(device="cpu")
        g.manual_seed(int(init_seed))
        self.W = nn.Parameter(torch.randn(width, width, generator=g) / math.sqrt(width))
        B = torch.zeros(width, 1)
        B[0, 0] = 1.0
        self.register_buffer("B", B)
        self.to(device)

    def forward_last(self, tokens):
        h = torch.zeros(len(tokens), self.N, device=tokens.device)
        for t in range(tokens.shape[1]):
            x = tokens[:, t].view(-1, 1)
            h = fast_phi((h + x @ self.B.T) @ self.W.T)
        for _ in range(T_AUTO):
            h = fast_phi(h @ self.W.T)
        return (h[:, 12] - h[:, 13]) / SQRT2


def eval_split(model, task, seed, split, n, L, invvar, device):
    u, y = gen_tokens(task, seed, split, n, L)
    xt = torch.from_numpy(u).to(device)
    yt = torch.from_numpy(y).to(device)
    with torch.no_grad():
        p = model.forward_last(xt)
        raw = float(((p - yt) ** 2).mean().item())
        nmse = raw * float(invvar)
    return nmse, raw


def train_one(task, width, seed, updates, batch, device):
    u_tr, y_tr = gen_tokens(task, seed, "train", 2048, L_TRAIN)
    ytr = torch.from_numpy(y_tr).to(device)
    xtr = torch.from_numpy(u_tr).to(device)
    var = ytr.var(unbiased=False).clamp_min(1e-8)
    invvar = 1.0 / var
    model = SeqLenARC(width, 9000 + seed, device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    rng = np.random.default_rng(seed + 2000)
    bidx = rng.integers(0, len(u_tr), size=(updates, batch))
    t0 = time.perf_counter()
    for step in range(updates):
        idx = bidx[step]
        pred = model.forward_last(xtr[idx])
        loss = (((pred - ytr[idx]) ** 2) * invvar).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        frac = step / max(1, updates - 1)
        lr = 3e-4 + (3e-3 - 3e-4) * 0.5 * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.step()
    wall = time.perf_counter() - t0
    val_nmse, _ = eval_split(model, task, seed, "val", 512, L_TRAIN, invvar, device)
    t8_nmse, t8_raw = eval_split(model, task, seed, "test", 2048, L_TRAIN, invvar, device)
    t4_nmse, t4_raw = eval_split(model, task, seed, "testL4", 1024, 4, invvar, device)
    t16_nmse, t16_raw = eval_split(model, task, seed, "testL16", 1024, 16, invvar, device)
    params = int(sum(p.numel() for p in model.parameters()))
    mac = (L_TRAIN + T_AUTO) * width * width + L_TRAIN * width
    return {
        "variant": f"{task}_w{width}", "task": task, "width": width, "seed": seed,
        "train_L": L_TRAIN, "autonomous_T": T_AUTO, "updates": updates, "batch": batch,
        "params": params, "mac_per_example": mac,
        "val_nmse_L8": val_nmse,
        "test_nmse_L8": t8_nmse, "test_raw_mse_L8": t8_raw,
        "test_nmse_L4": t4_nmse, "test_raw_mse_L4": t4_raw,
        "test_nmse_L16": t16_nmse, "test_raw_mse_L16": t16_raw,
        "pass_test_L8_nmse_001": bool(t8_nmse <= 0.01),
        "pass_test_L16_nmse_001": bool(t16_nmse <= 0.01),
        "wall_seconds": wall, "device": str(device),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--updates", type=int, default=800)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--widths", default="32,64")
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(x) for x in args.seeds.split(",")]
    widths = [int(x) for x in args.widths.split(",")]
    rows = []
    for task in TASKS:
        for width in widths:
            for seed in seeds:
                row = train_one(task, width, seed, args.updates, args.batch, device)
                rows.append(row)
                print(f"{task} w{width} s{seed}: L8={row['test_nmse_L8']:.4g} "
                      f"L4={row['test_nmse_L4']:.4g} L16={row['test_nmse_L16']:.4g} "
                      f"raw8={row['test_raw_mse_L8']:.4g} mac={row['mac_per_example']} "
                      f"wall={row['wall_seconds']:.1f}s", flush=True)
    with (HERE / f"sc_ab05_{args.tag}_runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for task in TASKS:
        for width in widths:
            v = f"{task}_w{width}"
            rs = [r for r in rows if r["variant"] == v]
            summary[v] = {
                "n": len(rs), "task": task, "width": width,
                "params": rs[0]["params"], "mac_per_example": rs[0]["mac_per_example"],
                "test_nmse_L8_mean": float(np.mean([r["test_nmse_L8"] for r in rs])),
                "test_nmse_L8_std": float(np.std([r["test_nmse_L8"] for r in rs], ddof=1)),
                "test_nmse_L4_mean": float(np.mean([r["test_nmse_L4"] for r in rs])),
                "test_nmse_L16_mean": float(np.mean([r["test_nmse_L16"] for r in rs])),
                "test_raw_mse_L8_mean": float(np.mean([r["test_raw_mse_L8"] for r in rs])),
                "test_raw_mse_L16_mean": float(np.mean([r["test_raw_mse_L16"] for r in rs])),
                "pass_L8": sum(bool(r["pass_test_L8_nmse_001"]) for r in rs),
                "pass_L16": sum(bool(r["pass_test_L16_nmse_001"]) for r in rs),
            }
    out = {"study": "sc_sequential_arc_v1_ab05", "tag": args.tag, "seeds": seeds,
           "updates": args.updates, "batch": args.batch, "widths": widths,
           "tasks": list(TASKS), "summary": summary}
    (HERE / f"sc_ab05_{args.tag}_summary.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
