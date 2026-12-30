"""Pilot: fixed Original ARC vs same-budget conventional baselines (graph-trained).

PyTorch baselines use a manual CUDA-graph trainer (forward/backward/AdamW/clip
captured; same batch stream as ARC) to make 6000-update runs practical.
ARC rows reused from pilot_v3 AdamW+cosine (N28, 8 seeds; subset seeds9801-9804
shown for head-to-head with baseline runs; full8 summary kept separately).
Baselines: LoopedTransformer d6/mlp16 (params443, MAC/ex6732), LT d8/mlp24
(params785, MAC/ex12432), direct MLP 3-112-3 (params787, MAC/ex672).
Pilot only; derived benchmark comparison; no frontier claim.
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "adaptive_self_organization"))
from src.h15_looped_transformer_model import LoopedTransformer  # noqa: E402

WIDTH = 28
HORIZON = 8
LR_HI, LR_LO, WD = 0.003, 0.0003, 0.01
BATCH = 32
UPDATES = 6000
TRAIN, VAL, TEST = 2048, 512, 2048
TIMES = np.array([1, 3, 5])
GROUPS = {
    "common": ["half_uv_square", "uv", "u2+v2"],
    "heterogeneous": ["u2", "uv", "u4"],
}
SEEDS = [9801, 9802, 9803, 9804]
ARC_CSV = HERE / "io_time_v3_adamwcos_runs.csv"


def draw(seed):
    rng = np.random.default_rng(seed)
    n = TRAIN + VAL + TEST
    xyz = rng.uniform(-0.5, 0.5, (n, 3))
    out = {}
    i = 0
    for name, m in (("train", TRAIN), ("val", VAL), ("test", TEST)):
        v = xyz[i:i + m]
        x = np.zeros((m, WIDTH))
        x[:, :3] = v
        out[name] = (x, v[:, 0], v[:, 1], v[:, 2])
        i += m
    return out


def val_for(kind, u, v, w):
    if kind == "u2": return u * u
    if kind == "uv": return u * v
    if kind == "half_uv_square": return 0.5 * (u + v) ** 2
    if kind == "u2+v2": return u * u + v * v
    if kind == "u4": return u ** 4
    raise ValueError(kind)


class MLP3(nn.Module):
    def __init__(self, hidden=112):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, hidden), nn.GELU(), nn.Linear(hidden, 3))

    def forward(self, raw):
        return self.net(raw)


def make_tf(name):
    if name == "LT_d6_m16":
        return LoopedTransformer(3, 6, 16, 6), 443, 6732
    if name == "LT_d8_m24":
        return LoopedTransformer(3, 8, 24, 6), 785, 12432
    if name == "MLP_h112":
        return MLP3(112), 787, 672
    raise ValueError(name)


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


def train_torch_graph(name, group, seed, device, updates, ckpt_every):
    sp = draw(seed)
    kinds = GROUPS[group]
    x_tr_raw = sp["train"][0][:, :3]
    u_tr, v_tr, w_tr = sp["train"][1], sp["train"][2], sp["train"][3]
    y_tr = np.stack([val_for(k, u_tr, v_tr, w_tr) for k in kinds], axis=1)
    var = np.array([float(np.var(y_tr[:, k])) for k in range(3)], dtype=np.float32)
    x_val_raw = sp["val"][0][:, :3].astype(np.float32)
    y_val = np.stack([val_for(k, *sp["val"][1:]) for k in kinds], axis=1).astype(np.float32)
    x_te_raw = sp["test"][0][:, :3].astype(np.float32)
    y_te = np.stack([val_for(k, *sp["test"][1:]) for k in kinds], axis=1).astype(np.float32)
    torch.manual_seed(seed + 4321)
    net, n_params, mac = make_tf(name)
    net = net.to(device)
    params = [p for p in net.parameters() if p.requires_grad]
    ms = [torch.zeros_like(p) for p in params]
    vs = [torch.zeros_like(p) for p in params]
    step_t = torch.zeros((), device=device)
    lr_t = torch.zeros((), device=device)
    clip_t = torch.tensor(1.0, device=device)
    xval = torch.tensor(x_val_raw, device=device)
    xte = torch.tensor(x_te_raw, device=device)
    iv = torch.tensor(1.0 / var, device=device)
    rng_b = np.random.default_rng(seed + 2000)
    idxs = [rng_b.integers(0, TRAIN, BATCH) for _ in range(updates)]
    sx = torch.zeros((BATCH, 3), dtype=torch.float32, device=device)
    sy = torch.zeros((BATCH, 3), dtype=torch.float32, device=device)
    # Precompute CPU batch tensors to copy fast
    bx = torch.tensor(np.stack([x_tr_raw[i] for i in idxs]), dtype=torch.float32)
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
        pred = net(sx)
        return (((pred - sy) ** 2) * iv).mean()

    saved = copy.deepcopy(net.state_dict())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            zero_grads()
            loss = loss_fn()
            loss.backward()
            clip_grads()
            with torch.no_grad():
                manual_adamw_step(params, ms, vs, step_t, lr_t, wd=WD)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    net.load_state_dict(saved)
    for m in ms: m.zero_()
    for v in vs: v.zero_()
    step_t.zero_()
    zero_grads()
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
            return net(x).cpu().numpy()
    gate001, gate01 = None, None
    curve = []
    t0 = time.perf_counter()
    for step in range(updates):
        frac = step / max(1, updates - 1)
        lr = LR_LO + (LR_HI - LR_LO) * 0.5 * (1.0 + math.cos(math.pi * frac))
        sx.copy_(bx[step])
        sy.copy_(by[step])
        lr_t.fill_(float(lr))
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
            net.train()
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    pt = eval_np(xte)
    nms_t = ((pt - y_te) ** 2).mean(axis=0) / var
    pv = eval_np(xval)
    nms_v = ((pv - y_val) ** 2).mean(axis=0) / var
    return {
        "model": name, "group": group, "seed": seed, "params": n_params,
        "mac_per_example": mac, "updates": updates,
        "val_max_nmse_final": float(nms_v.max()), "test_max_nmse": float(nms_t.max()),
        "test_nmse_per_time": json.dumps([float(x) for x in nms_t]),
        "first_val_gate_001": gate001, "first_val_gate_01": gate01,
        "pass_val_001": bool(nms_v.max() <= 0.01),
        "pass_test_001": bool(nms_t.max() <= 0.01),
        "wall_seconds": wall,
    }, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines", default="LT_d6_m16,LT_d8_m24,MLP_h112")
    ap.add_argument("--groups", default="common,heterogeneous")
    ap.add_argument("--seeds", default="9801,9802,9803,9804")
    ap.add_argument("--updates", type=int, default=UPDATES)
    ap.add_argument("--checkpoint-every", type=int, default=500)
    ap.add_argument("--tag", default="vs_baselines_v2")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    baselines = args.baselines.split(",")
    groups = args.groups.split(",")
    seeds = [int(x) for x in args.seeds.split(",")]
    rows, curves = [], []
    for name in baselines:
        for group in groups:
            for seed in seeds:
                row, curve = train_torch_graph(name, group, seed, device, args.updates, args.checkpoint_every)
                rows.append(row)
                curves.append({"model": name, "group": group, "seed": seed, "curve": curve})
                print(f"{name} {group} s{seed}: val={row['val_max_nmse_final']:.4g} "
                      f"test={row['test_max_nmse']:.4g} gate01={row['first_val_gate_01']} "
                      f"wall={row['wall_seconds']:.1f}s", flush=True)
    rows.sort(key=lambda r: (r["model"], r["group"], r["seed"]))
    with open(HERE / f"io_time_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    arc_rows = []
    if ARC_CSV.exists():
        for r in csv.DictReader(open(ARC_CSV, encoding="utf-8")):
            if r["recipe"] == "adamw_cosine" and r["group"] in groups and \
               int(r["seed"]) in seeds and int(r["width"]) == 28:
                arc_rows.append({
                    "model": f"ARC_N28_D{r['clamp_steps']}", "group": r["group"],
                    "seed": int(r["seed"]), "params": 28 * 28,
                    "mac_per_example": HORIZON * 28 * 28, "updates": int(r["updates"]),
                    "val_max_nmse_final": float(r["val_max_nmse_final"]),
                    "test_max_nmse": float(r["test_max_nmse"]),
                    "test_nmse_per_time": r["test_nmse_per_time"],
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
            gates001 = [r["first_val_gate_001"] for r in rs if r["first_val_gate_001"] is not None]
            gates01 = [r["first_val_gate_01"] for r in rs if r["first_val_gate_01"] is not None]
            summary[model][group] = {
                "n": len(rs), "params": rs[0]["params"], "mac_per_example": rs[0]["mac_per_example"],
                "pass_val_001": sum(r["pass_val_001"] for r in rs),
                "pass_test_001": sum(r["pass_test_001"] for r in rs),
                "median_val_max_nmse": float(np.median([r["val_max_nmse_final"] for r in rs])),
                "median_test_max_nmse": float(np.median([r["test_max_nmse"] for r in rs])),
                "gate_001_median": float(np.median(gates001)) if gates001 else None,
                "gate_01_median": float(np.median(gates01)) if gates01 else None,
            }
    out = {
        "study": "io_time_vs_baselines_v2",
        "description": "Fixed Original ARC N28 AdamW+cosine (pilot_v3 rows) vs CUDA-graph-trained PyTorch LoopedTransformer/MLP baselines on PS02 common/heterogeneous, 4 seeds, 6000 updates.",
        "updates": args.updates, "seeds": seeds, "groups": groups, "summary": summary,
        "limits": "Pilot only: 4 seeds, two synthetic groups; ARC CPU NumPy vs PyTorch GPU baselines (wall not compared); baseline lr recipe same AdamW+cosine not exhaustively tuned; params/MAC per example as stated; no frontier claim.",
    }
    (HERE / f"io_time_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (HERE / f"io_time_{args.tag}_curves.json").write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
