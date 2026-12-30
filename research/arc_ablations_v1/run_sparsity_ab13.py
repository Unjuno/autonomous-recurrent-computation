"""AB-13 sparsity: dense vs structured block masks vs post-training pruning.

Reports held-out NMSE, effective parameters/MAC and measured GPU forward
latency at batch1/batch512. Original frozen ARC is untouched; these are
derived execution/masking variants on the shared 5-seed synthetic task.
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

from run_ablations import activation_fn, make_data, draw_input, VariantNet, evaluate as eval_base

HERE = Path(__file__).resolve().parent
torch.set_num_threads(1)
SQRT2 = math.sqrt(2.0)


class BlockNet(nn.Module):
    def __init__(self, block_size, cfg, device):
        super().__init__()
        self.N = cfg["width"]
        self.horizon = cfg["horizon"]
        self.bs = int(block_size)
        self.nb = self.N // self.bs
        self.act = activation_fn("phi")
        g = torch.Generator(device="cpu")
        g.manual_seed(int(cfg.get("init_seed", 0)))
        blocks = []
        for _ in range(self.nb):
            W = torch.randn(self.bs, self.bs, generator=g) / math.sqrt(self.bs)
            blocks.append(nn.Parameter(W))
        self.blocks = nn.ParameterList(blocks)
        self.to(device)

    def forward(self, x):
        h = x
        outs = []
        for _ in range(self.horizon):
            hb = h.view(len(h), self.nb, self.bs)
            zs = [hb[:, i, :] @ self.blocks[i].T for i in range(self.nb)]
            z = torch.cat(zs, dim=1)
            h = self.act(z)
            o = (h[:, 12] - h[:, 13]) / SQRT2
            outs.append(o[:, None])
        return torch.stack(outs, dim=1)


def forward_with_W(x, W, horizon):
    h = x
    phi = activation_fn("phi")
    outs = []
    for _ in range(horizon):
        h = phi(h @ W.T)
        o = (h[:, 12] - h[:, 13]) / SQRT2
        outs.append(o[:, None])
    return torch.stack(outs, dim=1)


def eval_net_or_W(net, W, base, split, times, invvar, device):
    u, y = base[split]
    x = draw_input(u, net.N, device)
    yt = torch.from_numpy(y).to(device)
    with torch.no_grad():
        if W is None:
            out = net(x)[:, :, 0]
        else:
            out = forward_with_W(x, W, net.horizon)[:, :, 0]
        p = out[:, list(times)]
        nmse = ((p - yt) ** 2).mean(0) * invvar
    return [float(v) for v in nmse]


def measure_latency(fn, x1, x512, device, reps=30):
    for _ in range(5):
        fn(x1); fn(x512)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn(x1)
    torch.cuda.synchronize()
    ms1 = (time.perf_counter() - t0) / reps * 1000.0
    t0 = time.perf_counter()
    for _ in range(reps):
        fn(x512)
    torch.cuda.synchronize()
    ms512 = (time.perf_counter() - t0) / reps * 1000.0
    return ms1, ms512


def make_masks(W, keep_frac):
    with torch.no_grad():
        flat = W.detach().flatten()
        k = max(1, int(round(flat.numel() * keep_frac)))
        # top magnitude keep, deterministic tie by index
        idx = torch.argsort(flat.abs(), descending=True, stable=True)[:k]
        mask = torch.zeros_like(flat)
        mask[idx] = 1.0
        return mask.view_as(W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--updates", type=int, default=800)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(x) for x in args.seeds.split(",")]
    updates, batch = args.updates, args.batch
    cfg = {"width": 64, "horizon": 16, "times": [3, 7, 11]}
    rows = []

    for seed in seeds:
        base = make_data(seed, device)
        u_tr, y_tr_np = base["train"]
        y_tr = torch.from_numpy(y_tr_np).to(device)
        var = y_tr.var(dim=0, unbiased=False)
        invvar = 1.0 / torch.where(var > 0, var, torch.ones_like(var))
        times = cfg["times"]
        width, horizon = 64, 16
        rng_b = np.random.default_rng(seed + 2000)
        bidx = rng_b.integers(0, len(u_tr), size=(updates, batch))

        # Dense baseline
        net = VariantNet({**cfg, "init_seed": 9000 + seed}, device)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.01)
        t0 = time.perf_counter()
        for step in range(updates):
            idx = bidx[step]
            x = draw_input(u_tr[idx], width, device)
            yb = y_tr[idx]
            out = net(x)[:, :, 0]
            pred = out[:, list(times)]
            loss = (((pred - yb) ** 2) * invvar).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            frac = step / max(1, updates - 1)
            lr = 3e-4 + (3e-3 - 3e-4) * 0.5 * (1.0 + math.cos(math.pi * frac))
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.step()
        wall = time.perf_counter() - t0
        W_dense = net.Ws[0].detach().clone()
        x1 = torch.zeros(1, width, device=device); x512 = torch.zeros(512, width, device=device)
        with torch.no_grad():
            ms1, ms512 = measure_latency(lambda z: net(z), x1, x512, device)
        vn = eval_net_or_W(net, None, base, "val", times, invvar, device)
        tn = eval_net_or_W(net, None, base, "test", times, invvar, device)
        rows.append({
            "variant": "AB13_dense", "seed": seed, "density": 1.0,
            "nnz": width * width, "params_stored": width * width,
            "mac_per_example": horizon * width * width,
            "val_max_nmse": max(vn), "test_max_nmse": max(tn),
            "pass_val_001": bool(max(vn) <= 0.01), "pass_test_001": bool(max(tn) <= 0.01),
            "latency_batch1_ms": ms1, "latency_batch512_ms": ms512,
            "wall_seconds": wall, "note": "dense shared W",
        })

        # Post-training global magnitude pruning (no retraining)
        for frac, name in ((0.25, "AB13_prune25"), (0.5, "AB13_prune50"),
                           (0.75, "AB13_prune75"), (0.9, "AB13_prune90")):
            keep = 1.0 - frac
            mask = make_masks(W_dense, keep)
            Wp = W_dense * mask
            nnz = int((mask != 0).sum().item())
            with torch.no_grad():
                ms1p, ms512p = measure_latency(
                    lambda z, W=Wp: forward_with_W(z, W, horizon), x1, x512, device)
            vnp = eval_net_or_W(net, Wp, base, "val", times, invvar, device)
            tnp = eval_net_or_W(net, Wp, base, "test", times, invvar, device)
            rows.append({
                "variant": name, "seed": seed, "density": keep,
                "nnz": nnz, "params_stored": width * width,
                "mac_per_example": horizon * nnz,
                "val_max_nmse": max(vnp), "test_max_nmse": max(tnp),
                "pass_val_001": bool(max(vnp) <= 0.01), "pass_test_001": bool(max(tnp) <= 0.01),
                "latency_batch1_ms": ms1p, "latency_batch512_ms": ms512p,
                "wall_seconds": 0.0,
                "note": "post-training magnitude prune, masked dense kernel, no retrain",
            })

        # Structured block masks trained from scratch
        rng_s = np.random.default_rng(seed + 2000)
        bidx_s = rng_s.integers(0, len(u_tr), size=(updates, batch))
        for bs, name in ((32, "AB13_block32"), (16, "AB13_block16")):
            bnet = BlockNet(bs, {**cfg, "init_seed": 9000 + seed}, device)
            opt = torch.optim.AdamW(bnet.parameters(), lr=3e-3, weight_decay=0.01)
            t0 = time.perf_counter()
            for step in range(updates):
                idx = bidx_s[step]
                x = draw_input(u_tr[idx], width, device)
                yb = y_tr[idx]
                out = bnet(x)[:, :, 0]
                pred = out[:, list(times)]
                loss = (((pred - yb) ** 2) * invvar).mean()
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(bnet.parameters(), 1.0)
                frac = step / max(1, updates - 1)
                lr = 3e-4 + (3e-3 - 3e-4) * 0.5 * (1.0 + math.cos(math.pi * frac))
                for pg in opt.param_groups:
                    pg["lr"] = lr
                opt.step()
            wall_s = time.perf_counter() - t0
            nnz = width * bs
            with torch.no_grad():
                ms1s, ms512s = measure_latency(lambda z, n=bnet: n(z), x1, x512, device)
            vns = eval_net_or_W(bnet, None, base, "val", times, invvar, device)
            tns = eval_net_or_W(bnet, None, base, "test", times, invvar, device)
            rows.append({
                "variant": name, "seed": seed, "density": bs / width,
                "nnz": nnz, "params_stored": nnz,
                "mac_per_example": horizon * nnz,
                "val_max_nmse": max(vns), "test_max_nmse": max(tns),
                "pass_val_001": bool(max(vns) <= 0.01), "pass_test_001": bool(max(tns) <= 0.01),
                "latency_batch1_ms": ms1s, "latency_batch512_ms": ms512s,
                "wall_seconds": wall_s,
                "note": f"block-diagonal {bs}x{bs} blocks trained from scratch, block execution",
            })

    with (HERE / f"ab13_sparsity_{args.tag}_runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for name in sorted(set(r["variant"] for r in rows)):
        rs = [r for r in rows if r["variant"] == name]
        summary[name] = {
            "n": len(rs), "density": rs[0]["density"], "nnz": rs[0]["nnz"],
            "mac_per_example": rs[0]["mac_per_example"],
            "test_max_nmse_mean": float(np.mean([r["test_max_nmse"] for r in rs])),
            "test_max_nmse_std": float(np.std([r["test_max_nmse"] for r in rs], ddof=1)),
            "pass_test_001": sum(bool(r["pass_test_001"]) for r in rs),
            "latency_batch1_ms_mean": float(np.mean([r["latency_batch1_ms"] for r in rs])),
            "latency_batch512_ms_mean": float(np.mean([r["latency_batch512_ms"] for r in rs])),
            "wall_seconds_mean": float(np.mean([r["wall_seconds"] for r in rs])),
        }
    out = {"study": "arc_ablations_v1_ab13", "tag": args.tag, "seeds": seeds,
           "updates": updates, "batch": batch, "summary": summary}
    (HERE / f"ab13_sparsity_{args.tag}_summary.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
