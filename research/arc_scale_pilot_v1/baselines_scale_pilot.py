"""Baselines for ARC scale pilot: LoopedTransformer / Mamba-inspired SSM / RWKV-like.

Same tasks/data as arc_scale_pilot (horizon16, outputs at columns3,7,11, inputs
u,v,w ~ U[-0.4,0.4], train2048/val512/test2048), 6000 updates batch32 AdamW
wd0.01 + cosine lr3e-3->3e-4, 2 seeds 9801-9802, scales N56 and N112 matched
by analytic MAC per example (~ARC N^2*H) as closely as practical.
PyTorch baselines trained with CUDA-graph replay; ARC reference rows reused
from arc_scale_v1_runs.csv. Derived benchmark pilot only; no frontier claim.
"""
from __future__ import annotations
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import copy
import csv
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "adaptive_self_organization"))
from src.h15_looped_transformer_model import LoopedTransformer  # noqa: E402

HORIZON = 16
TIMES = (3, 7, 11)  # zero-based columns => t=4,8,12
LR_HI, LR_LO, WD = 0.003, 0.0003, 0.01
BATCH = 32
UPDATES = 6000
TRAIN, VAL, TEST = 2048, 512, 2048
GROUPS = {
    "common_long": ["half_uv_square", "uv", "u2+v2"],
    "heterogeneous_long": ["u2", "uv", "u4"],
}
SEEDS = [9801, 9802]
ARC_CSV = HERE / "arc_scale_v1_runs.csv"


class LoopedTransformerH(nn.Module):
    def __init__(self, n_tokens=3, d_model=12, mlp=14, horizon=16, out_steps=TIMES):
        super().__init__()
        self.n_tokens, self.d_model, self.horizon = n_tokens, d_model, horizon
        self.out_steps = tuple(out_steps)
        self.in_proj = nn.Linear(1, d_model)
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, d_model))
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attn_out = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp1 = nn.Linear(d_model, mlp)
        self.mlp2 = nn.Linear(mlp, d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, raw):
        h = self.in_proj(raw.unsqueeze(-1)) + self.pos
        outs = []
        for step in range(self.horizon):
            a = self.ln1(h)
            qkv = self.qkv(a)
            q, k, v = qkv.chunk(3, dim=-1)
            scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_model ** 0.5)
            attn = torch.softmax(scores, dim=-1)
            h = h + self.attn_out(torch.matmul(attn, v))
            h = h + self.mlp2(F.gelu(self.mlp1(self.ln2(h))))
            if step in self.out_steps:
                outs.append(self.head(h.mean(dim=1)).squeeze(-1))
        return torch.stack(outs, dim=1)


class DenseTanhRNN(nn.Module):
    """Same width/initial-input/recurrence as ARC, but tanh + learned scalar head."""
    def __init__(self, n=56, out_steps=TIMES, fixed_readout=False):
        super().__init__()
        self.n = n
        self.out_steps = tuple(out_steps)
        self.fixed_readout = fixed_readout
        self.W = nn.Parameter(torch.randn(n, n) / math.sqrt(n))
        if not fixed_readout:
            self.head = nn.Linear(n, 1)
            nn.init.normal_(self.head.weight, std=1.0 / math.sqrt(n))
            nn.init.zeros_(self.head.bias)

    def forward(self, raw):
        h = raw.new_zeros(raw.shape[0], self.n)
        h[:, :3] = raw
        outs = []
        for t in range(HORIZON):
            h = torch.tanh(h @ self.W.T)
            if t in self.out_steps:
                if self.fixed_readout:
                    outs.append((h[:, 12] - h[:, 13]) / math.sqrt(2.0))
                else:
                    outs.append(self.head(h).squeeze(-1))
        return torch.stack(outs, dim=1)


class ManualGRU(nn.Module):
    """Gated recurrent unit (PyTorch equations) with a shared scalar head."""
    def __init__(self, d=30, out_steps=TIMES):
        super().__init__()
        self.d = d
        self.out_steps = tuple(out_steps)
        k = 1.0 / math.sqrt(d)
        self.w_ih = nn.Parameter(torch.empty(3 * d, 3).uniform_(-k, k))
        self.w_hh = nn.Parameter(torch.empty(3 * d, d).uniform_(-k, k))
        self.b_ih = nn.Parameter(torch.empty(3 * d).uniform_(-k, k))
        self.b_hh = nn.Parameter(torch.empty(3 * d).uniform_(-k, k))
        self.head = nn.Linear(d, 1)
        nn.init.normal_(self.head.weight, std=k)
        nn.init.zeros_(self.head.bias)

    def forward(self, raw):
        B = raw.shape[0]
        d = self.d
        xproj = raw @ self.w_ih.T + self.b_ih  # (B,3d), constant over time
        h = raw.new_zeros(B, d)
        outs = []
        for t in range(HORIZON):
            gh = h @ self.w_hh.T + self.b_hh
            gi = xproj + gh
            r = torch.sigmoid(gi[:, :d])
            z = torch.sigmoid(gi[:, d:2 * d])
            n = torch.tanh(xproj[:, 2 * d:] + r * gh[:, 2 * d:])
            h = (1.0 - z) * n + z * h
            if t in self.out_steps:
                outs.append(self.head(h).squeeze(-1))
        return torch.stack(outs, dim=1)


class MLP3H(nn.Module):
    def __init__(self, hidden=448):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, hidden), nn.GELU(), nn.Linear(hidden, 3))

    def forward(self, raw):
        return self.net(raw)


class SelectiveSSM3(nn.Module):
    """Minimal diagonal selective-SSM diagnostic; degenerate on static input."""
    def __init__(self, d=478, horizon=16, out_steps=TIMES):
        super().__init__()
        self.d = d
        self.out_steps = tuple(out_steps)
        self.inp = nn.Linear(3, d)
        self.dt_proj = nn.Linear(3, d)
        self.head = nn.Linear(d, 1)

    def forward(self, raw):
        B = raw.shape[0]
        h = raw.new_zeros(B, self.d)
        outs = []
        u = F.silu(self.inp(raw))
        g = torch.exp(-F.softplus(self.dt_proj(raw)))
        for t in range(HORIZON):
            h = g * h + (1.0 - g) * u
            if t in self.out_steps:
                outs.append(self.head(h).squeeze(-1))
        return torch.stack(outs, dim=1)


class GatedDecay3(nn.Module):
    """Minimal RWKV-style decay diagnostic; degenerate on static input."""
    def __init__(self, d=478, horizon=16, out_steps=TIMES):
        super().__init__()
        self.d = d
        self.out_steps = tuple(out_steps)
        self.k_proj = nn.Linear(3, d)
        self.v_proj = nn.Linear(3, d)
        self.w_log = nn.Parameter(torch.zeros(d))
        self.head = nn.Linear(d, 1)

    def forward(self, raw):
        B = raw.shape[0]
        h = raw.new_zeros(B, self.d)
        decay = torch.sigmoid(self.w_log)
        k = torch.sigmoid(self.k_proj(raw))
        v = F.silu(self.v_proj(raw))
        outs = []
        for t in range(HORIZON):
            h = decay * h + k * v
            if t in self.out_steps:
                outs.append(self.head(h).squeeze(-1))
        return torch.stack(outs, dim=1)


def make_model(name, scale):
    # Match ARC params=scale^2, MAC/ex=HORIZON*scale^2 as closely as practical.
    if name == "LT":
        if scale == 56:
            # MAC = 192 d^2 + 96 d m + 294 d = 47304 (ARC 50176)
            return LoopedTransformerH(3, 12, 14), 192 * 144 + 96 * 12 * 14 + 294 * 12
        if scale == 112:
            # MAC = 192 d^2 + 96 d m + 294 d = 199746 (ARC 200704)
            return LoopedTransformerH(3, 27, 20), 192 * 729 + 96 * 27 * 20 + 294 * 27
    if name == "LT_PARAM":
        if scale == 56:
            # params 3134 ~= 3136; MAC = 140562 (~2.8x ARC)
            return LoopedTransformerH(3, 19, 36), 192 * 19 * 19 + 96 * 19 * 36 + 294 * 19
        if scale == 112:
            # params 12532 ~= 12544; MAC = 580860 (~2.9x ARC)
            return LoopedTransformerH(3, 42, 57), 192 * 42 * 42 + 96 * 42 * 57 + 294 * 42
    if name == "RNN_TANH":
        return DenseTanhRNN(scale), HORIZON * scale * scale + 3 * scale
    if name == "RNN_TANH_FIXED":
        return DenseTanhRNN(scale, fixed_readout=True), HORIZON * scale * scale
    if name == "GRU":
        d = 30 if scale == 56 else 62
        # x projection 9d once + H*3d^2 hidden matmuls + 3d scalar head
        return ManualGRU(d), HORIZON * 3 * d * d + 12 * d
    if name == "MLP":
        h = 448 if scale == 56 else 1792
        return MLP3H(h), 6 * h
    if name == "SSM":
        d = round(HORIZON * scale * scale / 41)
        # MAC/ex = 3d(in) + 3d(dt) + 2d*H + d*3(head at 3 steps) = 41d
        return SelectiveSSM3(d), 41 * d
    if name == "RWKV":
        d = round(HORIZON * scale * scale / 41)
        # MAC/ex = 3d(k) + 3d(v) + 2d*H + d*3(head at 3 steps) = 41d
        return GatedDecay3(d), 41 * d
    raise ValueError((name, scale))


def draw(seed):
    rng = np.random.default_rng(seed)
    n = TRAIN + VAL + TEST
    xyz = rng.uniform(-0.4, 0.4, (n, 3))
    out = {}
    i = 0
    for split, m in (("train", TRAIN), ("val", VAL), ("test", TEST)):
        v = xyz[i:i + m]
        out[split] = (v.astype(np.float64),)
        i += m
    return out


def val_for(kind, u, v, w):
    if kind == "u2": return u * u
    if kind == "uv": return u * v
    if kind == "half_uv_square": return 0.5 * (u + v) ** 2
    if kind == "u2+v2": return u * u + v * v
    if kind == "u4": return u ** 4
    raise ValueError(kind)


def manual_adamw_step(params, ms, vs, step_t, lr_t, beta1=0.9, beta2=0.999,
                      eps=1e-8, wd=0.01):
    step_t.add_(1.0)
    bc1 = 1.0 - beta1 ** step_t
    bc2 = 1.0 - beta2 ** step_t
    denom_bc2 = torch.sqrt(bc2)
    step_scale = lr_t / bc1
    wd_scale = 1.0 - lr_t * wd
    for p, m, v in zip(params, ms, vs):
        g = p.grad
        m.mul_(beta1).add_(g, alpha=1.0 - beta1)
        v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
        denom = v.sqrt() / denom_bc2 + eps
        p.mul_(wd_scale)
        p.sub_((m / denom) * step_scale)


def train_torch_graph(name, scale, group, seed, device, updates, ckpt_every):
    sp = draw(seed)
    kinds = GROUPS[group]
    raw_tr = sp["train"][0]
    u_tr, v_tr, w_tr = raw_tr[:, 0], raw_tr[:, 1], raw_tr[:, 2]
    y_tr = np.stack([val_for(k, u_tr, v_tr, w_tr) for k in kinds], axis=1).astype(np.float32)
    var = np.array([float(np.var(y_tr[:, k])) for k in range(3)], dtype=np.float32)
    raw_val = sp["val"][0].astype(np.float32)
    y_val = np.stack([val_for(k, *raw_val.T) for k in kinds], axis=1).astype(np.float32)
    raw_te = sp["test"][0].astype(np.float32)
    y_te = np.stack([val_for(k, *raw_te.T) for k in kinds], axis=1).astype(np.float32)
    torch.manual_seed(seed + 7654)
    net, mac = make_model(name, scale)
    net = net.to(device)
    n_params = int(sum(p.numel() for p in net.parameters()))
    params = [p for p in net.parameters() if p.requires_grad]
    ms = [torch.zeros_like(p) for p in params]
    vs = [torch.zeros_like(p) for p in params]
    step_t = torch.zeros((), device=device)
    lr_t = torch.zeros((), device=device)
    clip_t = torch.tensor(1.0, device=device)
    xval = torch.tensor(raw_val, device=device)
    xte = torch.tensor(raw_te, device=device)
    iv = torch.tensor(1.0 / var, device=device)
    rng_b = np.random.default_rng(seed + 2000)
    idxs = [rng_b.integers(0, TRAIN, BATCH) for _ in range(updates)]
    sx = torch.zeros((BATCH, 3), dtype=torch.float32, device=device)
    sy = torch.zeros((BATCH, 3), dtype=torch.float32, device=device)
    bx = torch.tensor(np.stack([raw_tr[i].astype(np.float32) for i in idxs]), dtype=torch.float32)
    by = torch.tensor(np.stack([y_tr[i] for i in idxs]), dtype=torch.float32)

    def zero_grads():
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            else:
                p.grad.zero_()

    def clip_grads():
        sq = None
        for p in params:
            s = p.grad.pow(2).sum()
            sq = s if sq is None else sq + s
        coef = torch.clamp(clip_t / (torch.sqrt(sq) + 1e-6), max=1.0)
        for p in params:
            p.grad.mul_(coef)

    def loss_fn():
        return (((net(sx) - sy) ** 2) * iv).mean()

    saved = copy.deepcopy(net.state_dict())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            zero_grads(); loss = loss_fn(); loss.backward(); clip_grads()
            with torch.no_grad():
                manual_adamw_step(params, ms, vs, step_t, lr_t, wd=WD)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    net.load_state_dict(saved)
    for m in ms: m.zero_()
    for v in vs: v.zero_()
    step_t.zero_(); zero_grads()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        zero_grads()
        loss = loss_fn()
        loss.backward()
        clip_grads()
        with torch.no_grad():
            manual_adamw_step(params, ms, vs, step_t, lr_t, wd=WD)

    def eval_np(x):
        net.eval()
        with torch.no_grad():
            out = net(x).cpu().numpy()
        net.train()
        return out
    gate001, gate01 = None, None
    curve = []
    t0 = time.perf_counter()
    for step in range(updates):
        frac = step / max(1, updates - 1)
        lr = LR_LO + (LR_HI - LR_LO) * 0.5 * (1.0 + math.cos(math.pi * frac))
        sx.copy_(bx[step]); sy.copy_(by[step]); lr_t.fill_(float(lr))
        g.replay()
        if (step + 1) % ckpt_every == 0 or step == 0:
            pv = eval_np(xval)
            nms = ((pv - y_val) ** 2).mean(axis=0) / var
            vmax = float(nms.max())
            curve.append([step + 1, vmax])
            if gate001 is None and vmax <= 0.01:
                gate001 = step + 1
            if gate01 is None and vmax <= 0.1:
                gate01 = step + 1
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    pt = eval_np(xte)
    nms_t = ((pt - y_te) ** 2).mean(axis=0) / var
    pv = eval_np(xval)
    nms_v = ((pv - y_val) ** 2).mean(axis=0) / var
    return {
        "model": f"{name}_N{scale}", "baseline": name, "scale": scale,
        "group": group, "seed": seed, "params": n_params, "mac_per_example": mac,
        "updates": updates, "val_max_nmse_final": float(nms_v.max()),
        "test_max_nmse": float(nms_t.max()),
        "test_nmse_per_time": json.dumps([float(x) for x in nms_t]),
        "first_val_gate_001": gate001, "first_val_gate_01": gate01,
        "pass_val_001": bool(nms_v.max() <= 0.01),
        "pass_test_001": bool(nms_t.max() <= 0.01),
        "wall_seconds": wall,
    }, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines", default="LT,SSM,RWKV")
    ap.add_argument("--scales", default="56,112")
    ap.add_argument("--groups", default="common_long,heterogeneous_long")
    ap.add_argument("--seeds", default="9801,9802")
    ap.add_argument("--updates", type=int, default=UPDATES)
    ap.add_argument("--checkpoint-every", type=int, default=500)
    ap.add_argument("--tag", default="baselines_scale_v1")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    baselines = args.baselines.split(",")
    scales = [int(x) for x in args.scales.split(",")]
    groups = args.groups.split(",")
    seeds = [int(x) for x in args.seeds.split(",")]
    rows, curves = [], []
    for name in baselines:
        for scale in scales:
            for group in groups:
                for seed in seeds:
                    row, curve = train_torch_graph(name, scale, group, seed, device, args.updates,
                                                   args.checkpoint_every)
                    rows.append(row)
                    curves.append({"model": row["model"], "group": group, "seed": seed,
                                   "curve": curve})
                    print(f"{row['model']} {group} s{seed}: params={row['params']} mac={row['mac_per_example']} "
                          f"val={row['val_max_nmse_final']:.4g} test={row['test_max_nmse']:.4g} "
                          f"gate01={row['first_val_gate_01']} wall={row['wall_seconds']:.1f}s",
                          flush=True)
    rows.sort(key=lambda r: (r["baseline"], r["scale"], r["group"], r["seed"]))
    with open(HERE / f"arc_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    # ARC rows subset matching baseline seeds/scales from arc_scale_v1_runs.csv
    arc_rows = []
    if ARC_CSV.exists():
        for r in csv.DictReader(open(ARC_CSV, encoding="utf-8")):
            if r["group"] in groups and int(r["seed"]) in seeds and int(r["width"]) in scales:
                arc_rows.append({
                    "model": f"ARC_N{r['width']}", "group": r["group"], "seed": int(r["seed"]),
                    "params": int(r["params"]), "mac_per_example": int(r["mac_per_example"]),
                    "updates": int(r["updates"]),
                    "val_max_nmse_final": float(r["val_max_nmse_final"]),
                    "test_max_nmse": float(r["test_max_nmse"]),
                    "first_val_gate_001": (None if r["first_val_gate_001"] in ("", "None")
                                           else int(r["first_val_gate_001"])),
                    "first_val_gate_01": (None if r["first_val_gate_01"] in ("", "None")
                                          else int(r["first_val_gate_01"])),
                    "pass_val_001": r["pass_val_001"] == "True",
                    "pass_test_001": r["pass_test_001"] == "True",
                })
    allrows = rows + arc_rows
    summary = {}
    for model in sorted({r["model"] for r in allrows}):
        summary[model] = {}
        for group in groups:
            rs = [r for r in allrows if r["model"] == model and r["group"] == group]
            if not rs:
                continue
            g001 = [r["first_val_gate_001"] for r in rs if r["first_val_gate_001"] is not None]
            g01 = [r["first_val_gate_01"] for r in rs if r["first_val_gate_01"] is not None]
            summary[model][group] = {
                "n": len(rs), "params": rs[0]["params"],
                "mac_per_example": rs[0]["mac_per_example"],
                "pass_val_001": sum(r["pass_val_001"] for r in rs),
                "pass_test_001": sum(r["pass_test_001"] for r in rs),
                "median_val_max_nmse": float(np.median([r["val_max_nmse_final"] for r in rs])),
                "median_test_max_nmse": float(np.median([r["test_max_nmse"] for r in rs])),
                "gate_001_median": float(np.median(g001)) if g001 else None,
                "gate_01_median": float(np.median(g01)) if g01 else None,
            }
    out = {
        "study": "arc_scale_baselines_v1",
        "description": "Fixed Original ARC N56/N112 horizon16 (from arc_scale_v1) vs CUDA-graph PyTorch LoopedTransformer/SSM/RWKV-like baselines matched by analytic MAC/ex, 2 seeds, 6000 updates.",
        "updates": args.updates, "seeds": seeds, "groups": groups,
        "scales": scales, "baselines": baselines, "summary": summary,
        "limits": f"Pilot only: {len(seeds)} baseline seeds, horizon16 synthetic scalar tasks, ARC CPU NumPy vs PyTorch GPU (wall not compared), baseline lr recipe AdamW+cosine not exhaustively tuned; no frontier-scale language claim.",
    }
    (HERE / f"arc_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (HERE / f"arc_{args.tag}_curves.json").write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
