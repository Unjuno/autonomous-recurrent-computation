"""P2 follow-up ARC ablations on the shared 5-seed synthetic regression task.

Covers AB-03 symmetry, AB-07 bias/constant coordinate, AB-11 explicit gate,
and AB-14 low-rank factorization. Original ARC (the frozen core) is untouched;
all variants are derived interventions on the shared task protocol.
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

from run_ablations import activation_fn, make_data

HERE = Path(__file__).resolve().parent
torch.set_num_threads(1)
SQRT2 = math.sqrt(2.0)


class P2Net(nn.Module):
    def __init__(self, cfg, device):
        super().__init__()
        self.cfg = cfg
        self.N = cfg["width"]
        self.horizon = cfg["horizon"]
        self.act = activation_fn(cfg.get("activation", "phi"))
        self.rank = cfg.get("rank")
        self.symmetry = cfg.get("symmetry", "asymmetric")
        self.bias = cfg.get("bias", "zero")
        self.const_init = bool(cfg.get("const_init", False))
        self.gate = cfg.get("gate", "none")
        g = torch.Generator(device="cpu")
        g.manual_seed(int(cfg.get("init_seed", 0)))
        if self.rank is None:
            W = torch.randn(self.N, self.N, generator=g) / math.sqrt(self.N)
            self.W = nn.Parameter(W)
        else:
            r = int(self.rank)
            U = torch.randn(self.N, r, generator=g) / math.sqrt(r)
            V = torch.randn(self.N, r, generator=g) / math.sqrt(self.N)
            self.U = nn.Parameter(U)
            self.V = nn.Parameter(V)
        if self.bias == "learned":
            self.b = nn.Parameter(torch.zeros(self.N))
        if self.gate == "explicit":
            self.g_w = nn.Parameter(torch.zeros(self.N))
            self.g_b = nn.Parameter(torch.zeros(self.N))
        self.to(device)

    def materialized_W(self):
        if self.rank is None:
            W = self.W
        else:
            W = self.U @ self.V.T
        if self.symmetry == "symmetric":
            W = 0.5 * (W + W.T)
        return W

    def forward(self, x):
        h = x
        outs = []
        for t in range(self.horizon):
            if self.rank is None:
                W = self.W
                if self.symmetry == "symmetric":
                    W = 0.5 * (W + W.T)
                z = h @ W.T
            else:
                # Efficient exact factorization W = U V^T: h W^T = ((h V) U^T)
                z = (h @ self.V) @ self.U.T
            if self.bias == "learned":
                z = z + self.b
            a = self.act(z)
            if self.gate == "explicit":
                gt = torch.sigmoid(h * self.g_w + self.g_b)
                h = gt * a + (1.0 - gt) * h
            else:
                h = a
            o = (h[:, 12] - h[:, 13]) / SQRT2
            outs.append(o[:, None])
        return torch.stack(outs, dim=1)


def draw_input_p2(u, width, const_init, device):
    x = torch.zeros(len(u), width, device=device)
    x[:, :3] = torch.from_numpy(u).to(device)
    if const_init:
        if width < 4:
            raise ValueError("constant initial coordinate needs width>=4")
        x[:, 3] = 1.0
    return x


def evaluate_p2(net, base, times, invvar, split, device):
    u, y = base[split]
    x = draw_input_p2(u, net.N, net.const_init, device)
    yt = torch.from_numpy(y).to(device)
    with torch.no_grad():
        out = net(x)[:, :, 0]
        # P2 fixed readout is always scalar column 0
        p = out[:, list(times)]
        nmse = ((p - yt) ** 2).mean(0) * invvar
    return [float(v) for v in nmse]


def spectral_metrics(W):
    Wn = W.detach().cpu().double().numpy()
    rho = float(np.max(np.abs(np.linalg.eigvals(Wn)))) if Wn.size else 0.0
    P = np.eye(Wn.shape[0], dtype=np.float64)
    roots = []
    for t in range(1, 17):
        P = P @ Wn
        sv = float(np.linalg.svd(P, compute_uv=False)[0])
        roots.append(sv ** (1.0 / t) if sv > 0 else 0.0)
    cycle = max(roots)
    transient = cycle / max(rho, 1e-12)
    return rho, transient, cycle


def train_config(name, cfg, seed, updates, batch, device):
    base = make_data(seed, device)
    u_tr, y_tr_np = base["train"]
    y_tr = torch.from_numpy(y_tr_np).to(device)
    var = y_tr.var(dim=0, unbiased=False)
    invvar = 1.0 / torch.where(var > 0, var, torch.ones_like(var))
    times = cfg["times"]
    width = cfg["width"]
    net = P2Net({**cfg, "init_seed": 9000 + seed}, device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.01)
    rng = np.random.default_rng(seed + 2000)
    bidx = rng.integers(0, len(u_tr), size=(updates, batch))
    t0 = time.perf_counter()
    for step in range(updates):
        idx = bidx[step]
        x = draw_input_p2(u_tr[idx], width, net.const_init, device)
        yb = y_tr[idx]
        out = net(x)[:, :, 0]
        pred = out[:, list(times)]
        loss = (((pred - yb) ** 2) * invvar).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        frac = step / max(1, updates - 1)
        lr = 3e-4 + (3e-3 - 3e-4) * 0.5 * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.step()
    wall = time.perf_counter() - t0
    vn = evaluate_p2(net, base, times, invvar, "val", device)
    tn = evaluate_p2(net, base, times, invvar, "test", device)
    W = net.materialized_W()
    rho, transient, cycle = spectral_metrics(W)
    params = int(sum(p.numel() for p in net.parameters()))
    if cfg.get("rank") is None:
        if net.symmetry == "symmetric":
            effective = width * (width + 1) // 2
            mat_mac = width * width
        else:
            effective = width * width
            mat_mac = width * width
    else:
        effective = 2 * width * int(cfg["rank"])
        mat_mac = 2 * width * int(cfg["rank"])
    extra_mac = 0
    if net.bias == "learned":
        extra_mac += width
    if net.gate == "explicit":
        extra_mac += 3 * width  # elementwise gate + blend (MAC proxy)
    mac = int(cfg["horizon"] * (mat_mac + extra_mac))
    return {
        "variant": name, "seed": seed, "width": width, "horizon": cfg["horizon"],
        "times": json.dumps(times), "rank": cfg.get("rank"),
        "symmetry": net.symmetry, "bias": net.bias, "const_init": net.const_init,
        "gate": net.gate, "updates": updates, "batch": batch,
        "params": params, "effective_params": effective, "mac_per_example": mac,
        "val_max_nmse": max(vn), "test_max_nmse": max(tn),
        "val_nmse_per_target": json.dumps(vn), "test_nmse_per_target": json.dumps(tn),
        "rho": rho, "transient_gain": float(transient), "cycle_gain": float(cycle),
        "pass_val_001": bool(max(vn) <= 0.01), "pass_test_001": bool(max(tn) <= 0.01),
        "wall_seconds": wall, "device": str(device),
    }


def configs():
    base = {"width": 64, "horizon": 16, "times": [3, 7, 11]}
    C = {"baseline": dict(base)}
    C["AB03_symmetric"] = {**base, "symmetry": "symmetric"}
    C["AB07_learned_bias"] = {**base, "bias": "learned"}
    C["AB07_const_init"] = {**base, "const_init": True}
    C["AB11_explicit_gate"] = {**base, "gate": "explicit"}
    for r in (64, 48, 32, 16, 8):
        C[f"AB14_rank{r}"] = {**base, "rank": r}
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="all")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--updates", type=int, default=800)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    C = configs()
    names = list(C) if args.variants == "all" else args.variants.split(",")
    seeds = [int(x) for x in args.seeds.split(",")]
    rows = []
    for name in names:
        for seed in seeds:
            row = train_config(name, C[name], seed, args.updates, args.batch, device)
            rows.append(row)
            print(f"{name} s{seed}: val={row['val_max_nmse']:.4g} test={row['test_max_nmse']:.4g} "
                  f"rho={row['rho']:.3f} trans={row['transient_gain']:.3f} "
                  f"params={row['params']} eff={row['effective_params']} mac={row['mac_per_example']} "
                  f"wall={row['wall_seconds']:.1f}s", flush=True)
    with (HERE / f"arc_ablation_p2_{args.tag}_runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for name in names:
        rs = [r for r in rows if r["variant"] == name]
        if not rs:
            continue
        summary[name] = {
            "n": len(rs), "params": rs[0]["params"],
            "effective_params": rs[0]["effective_params"],
            "mac_per_example": rs[0]["mac_per_example"],
            "val_max_nmse_mean": float(np.mean([r["val_max_nmse"] for r in rs])),
            "val_max_nmse_std": float(np.std([r["val_max_nmse"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
            "test_max_nmse_mean": float(np.mean([r["test_max_nmse"] for r in rs])),
            "test_max_nmse_std": float(np.std([r["test_max_nmse"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
            "pass_val_001": sum(bool(r["pass_val_001"]) for r in rs),
            "pass_test_001": sum(bool(r["pass_test_001"]) for r in rs),
            "rho_mean": float(np.mean([r["rho"] for r in rs])),
            "transient_gain_mean": float(np.mean([r["transient_gain"] for r in rs])),
            "cycle_gain_mean": float(np.mean([r["cycle_gain"] for r in rs])),
        }
    out = {"study": "arc_ablations_v1_p2", "tag": args.tag, "updates": args.updates,
           "batch": args.batch, "seeds": seeds, "summary": summary}
    (HERE / f"arc_ablation_p2_{args.tag}_summary.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
