"""Pilot: fixed Original ARC vs same-budget conventional baselines on PS02 groups.

ARC rows are reused from pilot_v3 AdamW+cosine (fixed Original ARC core: single W,
fixed phi, fixed readout; params N^2; MAC/ex = horizon*N^2 = 8*28^2 = 6272 for N28).
Baselines (PyTorch, AdamW wd0.01 + cosine lr3e-3->3e-4, 6000 updates batch32,
4 seeds 9801-9804, same common/heterogeneous tasks and data splits):
  - LoopedTransformer (h15_looped_transformer_model) n_tokens=3, d_model=6, mlp=16
    params 443, analytic MAC/ex 6732 (~same MAC as ARC N28, fewer params)
  - LoopedTransformer d_model=8, mlp=24
    params 785 (~same params as ARC N28), MAC/ex 12432 (~2x ARC MAC)
  - Direct MLP 3-112-3 GELU (no recurrence; params 787 ~same as ARC N28, MAC/ex 672)
Pilot only; derived/benchmark comparison, no broad frontier claim.
"""
from __future__ import annotations
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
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
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "adaptive_self_organization"))
from arc.core import adam_update, loss_grad, rollout, AdamState  # noqa: E402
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


def train_torch(name, group, seed, device, updates, ckpt_every):
    sp = draw(seed)
    kinds = GROUPS[group]
    x_tr_raw = sp["train"][0][:, :3]
    u_tr, v_tr, w_tr = sp["train"][1], sp["train"][2], sp["train"][3]
    y_tr = np.stack([val_for(k, u_tr, v_tr, w_tr) for k in kinds], axis=1)
    var = np.array([float(np.var(y_tr[:, k])) for k in range(3)])
    x_val_raw = sp["val"][0][:, :3]
    y_val = np.stack([val_for(k, *sp["val"][1:]) for k in kinds], axis=1)
    x_te_raw = sp["test"][0][:, :3]
    y_te = np.stack([val_for(k, *sp["test"][1:]) for k in kinds], axis=1)
    torch.manual_seed(seed + 4321)
    net, n_params, mac = make_tf(name)
    net = net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR_HI, weight_decay=WD)
    rng_b = np.random.default_rng(seed + 2000)
    batch_idx = [rng_b.integers(0, TRAIN, BATCH) for _ in range(updates)]
    xtr = torch.tensor(x_tr_raw, dtype=torch.float32, device=device)
    ytr = torch.tensor(y_tr, dtype=torch.float32, device=device)
    xval = torch.tensor(x_val_raw, dtype=torch.float32, device=device)
    xte = torch.tensor(x_te_raw, dtype=torch.float32, device=device)
    iv = torch.tensor(1.0 / var, dtype=torch.float32, device=device)

    def eval_t(model, x):
        model.eval()
        with torch.no_grad():
            pred = model(x)
        model.train()
        return pred.cpu().numpy()

    gate001 = None
    gate01 = None
    curve = []
    t0 = time.perf_counter()
    for step in range(updates):
        frac = step / max(1, updates - 1)
        lr = LR_LO + (LR_HI - LR_LO) * 0.5 * (1.0 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = torch.tensor(batch_idx[step], dtype=torch.long, device=device)
        opt.zero_grad()
        pred = net(xtr[idx])
        loss = (((pred - ytr[idx]) ** 2) * iv).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if (step + 1) % ckpt_every == 0 or step == 0:
            pv = eval_t(net, xval)
            nms = ((pv - y_val) ** 2).mean(axis=0) / var
            vmax = float(nms.max())
            curve.append([step + 1, vmax])
            if gate001 is None and vmax <= 0.01:
                gate001 = step + 1
            if gate01 is None and vmax <= 0.1:
                gate01 = step + 1
    wall = time.perf_counter() - t0
    pt = eval_t(net, xte)
    nms_t = ((pt - y_te) ** 2).mean(axis=0) / var
    pv = eval_t(net, xval)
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
    ap.add_argument("--tag", default="vs_baselines_v1")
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
                row, curve = train_torch(name, group, seed, device, args.updates, args.checkpoint_every)
                rows.append(row)
                curves.append({"model": name, "group": group, "seed": seed, "curve": curve})
                print(f"{name} {group} s{seed}: val={row['val_max_nmse_final']:.4g} "
                      f"test={row['test_max_nmse']:.4g} gate01={row['first_val_gate_01']} "
                      f"wall={row['wall_seconds']:.1f}s", flush=True)
    rows.sort(key=lambda r: (r["model"], r["group"], r["seed"]))
    with open(HERE / f"io_time_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    # ARC comparison rows from existing AdamW+cosine CSV, restricted to same seeds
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
                    "first_val_gate_001": (None if r["first_val_gate_001"] in ("", "None")
                                           else int(r["first_val_gate_001"])),
                    "first_val_gate_01": (None if r["first_val_gate_01"] in ("", "None")
                                          else int(r["first_val_gate_01"])),
                    "pass_val_001": r["pass_val_001"] == "True",
                    "pass_test_001": r["pass_test_001"] == "True",
                })
    summary = {}
    allrows = rows + arc_rows
    for model in sorted({r["model"] for r in allrows}):
        summary[model] = {}
        for group in groups:
            rs = [r for r in allrows if r["model"] == model and r["group"] == group]
            if not rs:
                continue
            summary[model][group] = {
                "n": len(rs),
                "params": rs[0]["params"], "mac_per_example": rs[0]["mac_per_example"],
                "pass_val_001": sum(r["pass_val_001"] for r in rs),
                "pass_test_001": sum(r["pass_test_001"] for r in rs),
                "median_val_max_nmse": float(np.median([r["val_max_nmse_final"] for r in rs])),
                "median_test_max_nmse": float(np.median([r["test_max_nmse"] for r in rs])),
                "gate_001_median": (None if all(r["first_val_gate_001"] is None for r in rs)
                                    else float(np.median([r["first_val_gate_001"] for r in rs
                                                          if r["first_val_gate_001"] is not None]))),
                "gate_01_median": (None if all(r["first_val_gate_01"] is None for r in rs)
                                   else float(np.median([r["first_val_gate_01"] for r in rs
                                                         if r["first_val_gate_01"] is not None]))),
            }
    out = {
        "study": "io_time_vs_baselines_v1",
        "description": "Fixed Original ARC (N28, reused pilot_v3 AdamW+cosine rows) vs PyTorch LoopedTransformer and direct MLP baselines on PS02 common/heterogeneous tasks, 4 seeds, 6000 updates.",
        "updates": args.updates, "seeds": seeds, "groups": groups,
        "summary": summary,
        "limits": "Pilot only: 4 seeds, two synthetic groups, scalar/scalar regression task; ARC uses CPU NumPy core, baselines PyTorch GPU; baseline lr recipe same AdamW+cosine (not exhaustively tuned); params/MAC per example as stated; no language/Transformer frontier claim.",
    }
    (HERE / f"io_time_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (HERE / f"io_time_{args.tag}_curves.json").write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
