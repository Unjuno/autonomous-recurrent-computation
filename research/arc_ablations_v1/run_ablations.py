"""Controlled ARC ablation batch (P0/P1 from ABLATION_TASKS) on a shared synthetic regression task.

Original ARC = phi + one shared dense W + fixed differential readout (12,13), one-shot input.
All variants are derived controlled interventions, NOT Original ARC; core file untouched.
Synthetic task: inputs u,v,w~U[-0.4,0.4] in coords0..2; three normalized MSE targets
(0.5(u+v)^2, uv, u^2+v^2) at three readout times. Train2048/val512/test2048;
batch128 cosine AdamW lr3e-3->3e-4 wd0.01 clip1.0; paired seeds0..4; fixed splits per seed.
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
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
torch.set_num_threads(1)


def activation_fn(kind):
    if kind == "phi":
        def phi(z):
            qlo = torch.clamp(1.0 + 0.8 * (-0.5 - z), min=1e-12)
            qhi = torch.clamp(1.0 + 4.0 * (z - 0.5), min=1e-12)
            h = torch.where(z < -0.5, -1.0 + 0.625 / qlo,
                            torch.where(z > 0.5, 1.0 - 0.375 / qhi, z + 0.5 * z * z))
            return h
        return phi
    if kind == "tanh":
        return torch.tanh
    if kind == "relu":
        return F.relu
    if kind == "central_quad_clip":
        return lambda z: torch.clamp(z + 0.5 * z * z, -1.0, 1.0)
    raise ValueError(kind)


class VariantNet(nn.Module):
    def __init__(self, cfg, device):
        super().__init__()
        self.cfg = cfg
        self.N = cfg["width"]
        self.horizon = cfg["horizon"]
        self.act = activation_fn(cfg.get("activation", "phi"))
        self.sharing = cfg.get("sharing", "tied")
        self.period = int(cfg.get("period", 1))
        self.reinject = bool(cfg.get("reinject", False))
        self.readout = cfg.get("readout", "fixed")
        nmat = self.horizon if self.sharing == "untied" else (self.period if self.sharing == "periodic" else 1)
        g = torch.Generator(device="cpu")
        g.manual_seed(int(cfg.get("init_seed", 0)))
        mats = []
        for _ in range(nmat):
            W = torch.randn(self.N, self.N, generator=g) / math.sqrt(self.N)
            mats.append(nn.Parameter(W))
        self.Ws = nn.ParameterList(mats)
        if self.readout == "learned":
            c = torch.zeros(self.N)
            c[12] = 1.0 / math.sqrt(2.0)
            c[13] = -1.0 / math.sqrt(2.0)
            self.c = nn.Parameter(c)
        self.zero_self = bool(cfg.get("zero_self", False))
        if self.zero_self:
            with torch.no_grad():
                for W in self.Ws:
                    W.fill_diagonal_(0.0)
        self.to(device)

    def forward(self, x):
        h = x
        outs = []
        for t in range(self.horizon):
            if self.sharing == "untied":
                W = self.Ws[t]
            elif self.sharing == "periodic":
                W = self.Ws[t % self.period]
            else:
                W = self.Ws[0]
            z = h @ W.T
            if self.reinject:
                z = z + x
            h = self.act(z)
            if self.readout == "learned":
                o = (h @ self.c)[:, None]
            elif self.readout == "multi_fixed":
                o = torch.stack([
                    (h[:, 12] - h[:, 13]) / math.sqrt(2.0),
                    (h[:, 14] - h[:, 15]) / math.sqrt(2.0),
                    (h[:, 16] - h[:, 17]) / math.sqrt(2.0),
                ], dim=1)
            else:
                o = ((h[:, 12] - h[:, 13]) / math.sqrt(2.0))[:, None]
            outs.append(o)
        return torch.stack(outs, dim=1)  # B,H,nout

    def project(self):
        if self.zero_self:
            with torch.no_grad():
                for W in self.Ws:
                    W.fill_diagonal_(0.0)


def make_data(seed, device):
    rng = np.random.default_rng(7000 + seed)
    ntr, nva, nte = 2048, 512, 2048
    xyz = rng.uniform(-0.4, 0.4, (ntr + nva + nte, 3)).astype(np.float32)
    splits = {"train": xyz[:ntr], "val": xyz[ntr:ntr + nva], "test": xyz[ntr + nva:]}
    out = {}
    for name, v in splits.items():
        u, v2, w = v[:, 0], v[:, 1], v[:, 2]
        y = np.stack([0.5 * (u + v2) ** 2, u * v2, u * u + v2 * v2], axis=1).astype(np.float32)
        out[name] = (v, y)
    return out


def draw_input(u, width, device):
    x = torch.zeros(len(u), width, device=device)
    x[:, :3] = torch.from_numpy(u).to(device)
    return x


def pred_for(net, out, cfg, times):
    preds = []
    for j, t in enumerate(times):
        col = j if cfg.get("readout", "fixed") == "multi_fixed" else 0
        preds.append(out[:, t, col])
    return torch.stack(preds, dim=1)


def evaluate(net, base, width, times, invvar, split, device):
    u, y = base[split]
    x = draw_input(u, width, device)
    yt = torch.from_numpy(y).to(device)
    with torch.no_grad():
        out = net(x)
        pred = pred_for(net, out, net.cfg, times)
        nmse = ((pred - yt) ** 2).mean(0) * invvar
    return [float(v) for v in nmse]


def train_config(name, cfg, seed, updates, batch, device):
    base = make_data(seed, device)
    u_tr, y_tr_np = base["train"]
    y_tr = torch.from_numpy(y_tr_np).to(device)
    var = y_tr.var(dim=0, unbiased=False)
    invvar = 1.0 / torch.where(var > 0, var, torch.ones_like(var))
    width = cfg["width"]
    times = cfg["times"]
    net = VariantNet({**cfg, "init_seed": 9000 + seed}, device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.01)
    rng = np.random.default_rng(seed + 2000)
    batch_idx = rng.integers(0, len(u_tr), size=(updates, batch))
    t0 = time.perf_counter()
    for step in range(updates):
        idx = batch_idx[step]
        x = draw_input(u_tr[idx], width, device)
        yb = y_tr[idx]
        out = net(x)
        pred = pred_for(net, out, cfg, times)
        if cfg.get("loss_mode", "intermediate") == "terminal":
            loss = (((pred[:, 2] - yb[:, 2]) ** 2) * invvar[2]).mean()
        elif cfg.get("loss_mode", "intermediate") == "curriculum":
            frac = step / max(1, updates - 1)
            if frac < 0.4:
                loss = (((pred[:, 0] - yb[:, 0]) ** 2) * invvar[0]).mean()
            elif frac < 0.6:
                loss = ((((pred[:, :2] - yb[:, :2]) ** 2) * invvar[:2]).mean())
            else:
                loss = (((pred - yb) ** 2) * invvar).mean()
        else:
            loss = (((pred - yb) ** 2) * invvar).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        frac = step / max(1, updates - 1)
        lr = 3e-4 + (3e-3 - 3e-4) * 0.5 * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.step()
        net.project()
    wall = time.perf_counter() - t0
    vn = evaluate(net, base, width, times, invvar, "val", device)
    tn = evaluate(net, base, width, times, invvar, "test", device)
    params = int(sum(p.numel() for p in net.parameters()))
    mac = int(cfg["horizon"] * width * width + (cfg["horizon"] * width if cfg.get("readout") == "learned" else 0))
    return {
        "variant": name, "seed": seed, "activation": cfg.get("activation", "phi"),
        "sharing": cfg.get("sharing", "tied"), "period": cfg.get("period", 1),
        "width": width, "horizon": cfg["horizon"], "times": json.dumps(times),
        "readout": cfg.get("readout", "fixed"), "reinject": cfg.get("reinject", False),
        "loss_mode": cfg.get("loss_mode", "intermediate"), "zero_self": cfg.get("zero_self", False),
        "updates": updates, "batch": batch, "params": params, "mac_per_example": mac,
        "val_max_nmse": max(vn), "test_max_nmse": max(tn),
        "val_nmse_per_target": json.dumps(vn), "test_nmse_per_target": json.dumps(tn),
        "pass_val_001": bool(max(vn) <= 0.01), "pass_test_001": bool(max(tn) <= 0.01),
        "wall_seconds": wall, "device": str(device),
    }


def configs():
    base = {"width": 64, "horizon": 16, "times": [3, 7, 11]}
    C = {"baseline": dict(base)}
    # AB-01 activation
    for act in ("tanh", "relu", "central_quad_clip"):
        C[f"AB01_{act}"] = {**base, "activation": act}
    # AB-02 weight sharing / parameter matching
    C["AB02_untied64"] = {**base, "sharing": "untied"}
    C["AB02_tied_width256"] = {**base, "width": 256}
    # AB-05 width sweep
    for w in (16, 32, 128):
        C[f"AB05_width{w}"] = {**base, "width": w}
    # AB-06 horizon sweep (targets at quarter/half/three-quarter horizon)
    C["AB06_horizon8"] = {"width": 64, "horizon": 8, "times": [2, 4, 6]}
    C["AB06_horizon24"] = {"width": 64, "horizon": 24, "times": [6, 12, 18]}
    # AB-08 readout
    C["AB08_learned"] = {**base, "readout": "learned"}
    C["AB08_multi_fixed"] = {**base, "readout": "multi_fixed"}
    # AB-09 input reinjection (streaming interface variant, not Original ARC)
    C["AB09_reinject"] = {**base, "reinject": True}
    # AB-10 matrix count K
    for k in (2, 3, 4):
        C[f"AB10_periodicK{k}"] = {**base, "sharing": "periodic", "period": k}
    # AB-15 reward timing
    C["AB15_terminal"] = {**base, "loss_mode": "terminal"}
    C["AB15_curriculum"] = {**base, "loss_mode": "curriculum"}
    # AB-04 self connections off (P2 quick structural ablation)
    C["AB04_zero_self"] = {**base, "zero_self": True}
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="all")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--updates", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--tag", default="pilot")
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
                  f"params={row['params']} mac={row['mac_per_example']} wall={row['wall_seconds']:.1f}s", flush=True)
    with (HERE / f"arc_ablation_{args.tag}_runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for name in names:
        rs = [r for r in rows if r["variant"] == name]
        if not rs:
            continue
        summary[name] = {
            "n": len(rs), "params": rs[0]["params"], "mac_per_example": rs[0]["mac_per_example"],
            "val_max_nmse_mean": float(np.mean([r["val_max_nmse"] for r in rs])),
            "val_max_nmse_std": float(np.std([r["val_max_nmse"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
            "test_max_nmse_mean": float(np.mean([r["test_max_nmse"] for r in rs])),
            "test_max_nmse_std": float(np.std([r["test_max_nmse"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
            "pass_val_001": sum(r["pass_val_001"] for r in rs),
            "pass_test_001": sum(r["pass_test_001"] for r in rs),
        }
    out = {"study": "arc_ablations_v1", "tag": args.tag, "updates": args.updates,
           "batch": args.batch, "seeds": seeds, "summary": summary}
    (HERE / f"arc_ablation_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
