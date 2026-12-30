"""AB-16 precision: FP64/FP32 training and state/weight/accumulator precision.

Trains width64 phi ARC on the shared synthetic task for paired seeds0..4 in
FP32, FP64, BF16 autocast and FP16 autocast. Then takes the FP32 trained
weights for each seed and evaluates inference-only precision interventions:
FP64, BF16/FP16/INT8 weights, states, both, and FP16/BF16 chunked-accumulator
simulation. Original frozen core is untouched; all are derived precision
variants of the same task protocol.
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

from run_ablations import activation_fn, make_data, draw_input, VariantNet, evaluate

HERE = Path(__file__).resolve().parent
torch.set_num_threads(1)
SQRT2 = math.sqrt(2.0)


def evaluate_prec(net, base, width, times, invvar, split, device, double):
    u, y = base[split]
    x = draw_input(u, width, device)
    if double:
        x = x.double()
    yt = torch.from_numpy(y).to(device)
    if double:
        yt = yt.double()
    with torch.no_grad():
        out = net(x)[:, :, 0]
        pred = out[:, list(times)]
        nmse = ((pred - yt) ** 2).mean(0) * invvar
    return [float(v) for v in nmse]


def train_one(precision, seed, updates, batch, device):
    base = make_data(seed, device)
    u_tr, y_tr_np = base["train"]
    y_tr = torch.from_numpy(y_tr_np).to(device)
    var = y_tr.var(dim=0, unbiased=False)
    invvar = 1.0 / torch.where(var > 0, var, torch.ones_like(var))
    width, horizon = 64, 16
    times = [3, 7, 11]
    cfg = {"width": width, "horizon": horizon, "times": times}
    net = VariantNet({**cfg, "init_seed": 9000 + seed}, device)
    if precision == "fp64":
        net = net.double()
        y_tr_use = y_tr.double()
        inv_use = invvar.double()
    else:
        y_tr_use = y_tr
        inv_use = invvar
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.01)
    rng = np.random.default_rng(seed + 2000)
    bidx = rng.integers(0, len(u_tr), size=(updates, batch))
    scaler = torch.cuda.amp.GradScaler(enabled=(precision == "fp16" and device.type == "cuda"))
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    t0 = time.perf_counter()
    for step in range(updates):
        idx = bidx[step]
        x = draw_input(u_tr[idx], width, device)
        if precision == "fp64":
            x = x.double()
        yb = y_tr_use[idx]
        opt.zero_grad()
        if precision in ("bf16", "fp16"):
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                out = net(x)[:, :, 0]
                pred = out[:, list(times)]
                loss = (((pred - yb) ** 2) * inv_use).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            frac = step / max(1, updates - 1)
            lr = 3e-4 + (3e-3 - 3e-4) * 0.5 * (1.0 + math.cos(math.pi * frac))
            for pg in opt.param_groups:
                pg["lr"] = lr
            scaler.step(opt)
            scaler.update()
        else:
            out = net(x)[:, :, 0]
            pred = out[:, list(times)]
            loss = (((pred - yb) ** 2) * inv_use).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            frac = step / max(1, updates - 1)
            lr = 3e-4 + (3e-3 - 3e-4) * 0.5 * (1.0 + math.cos(math.pi * frac))
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.step()
    wall = time.perf_counter() - t0
    if precision == "fp64":
        vn = evaluate_prec(net, base, width, times, inv_use, "val", device, True)
        tn = evaluate_prec(net, base, width, times, inv_use, "test", device, True)
    else:
        net = net.float()
        vn = evaluate_prec(net, base, width, times, invvar, "val", device, False)
        tn = evaluate_prec(net, base, width, times, invvar, "test", device, False)
    row = {
        "variant": f"train_{precision}", "precision": precision, "seed": seed,
        "val_max_nmse": max(vn), "test_max_nmse": max(tn),
        "val_nmse_per_target": json.dumps(vn), "test_nmse_per_target": json.dumps(tn),
        "pass_val_001": bool(max(vn) <= 0.01), "pass_test_001": bool(max(tn) <= 0.01),
        "params": int(sum(p.numel() for p in net.parameters())),
        "mac_per_example": horizon * width * width,
        "wall_seconds": wall, "device": str(device),
    }
    state = {k: v.detach().float().cpu() for k, v in net.state_dict().items()}
    return row, state, base, invvar


def quantize_int8_rows(W):
    scale = W.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
    Wq = torch.round(W / scale).clamp(-127, 127) * scale
    return Wq


def quantize_int8_state(h):
    scale = h.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
    return torch.round(h / scale).clamp(-127, 127) * scale


def matmul_chunk_acc(h, W, dtype, chunk=8):
    z = torch.zeros(h.shape[0], W.shape[0], device=h.device, dtype=dtype)
    for k0 in range(0, h.shape[1], chunk):
        part = h[:, k0:k0 + chunk].to(dtype) @ W[:, k0:k0 + chunk].T.to(dtype)
        z = (z + part).to(dtype)
    return z.float()


def forward_mode(net, x, mode):
    phi = activation_fn("phi")
    W0 = net.Ws[0]
    horizon = net.horizon
    h = x
    if mode == "fp64_ref":
        h = h.double()
        W = W0.double()
        outs = []
        for _ in range(horizon):
            h = phi(h @ W.T)
            outs.append(((h[:, 12] - h[:, 13]) / SQRT2).float())
        return torch.stack(outs, dim=1)
    W = W0
    weight_mode = None
    state_mode = None
    if mode == "bf16_weights":
        weight_mode = "bf16"
    elif mode == "fp16_weights":
        weight_mode = "fp16"
    elif mode == "int8_weights":
        weight_mode = "int8"
    elif mode == "bf16_state":
        state_mode = "bf16"
    elif mode == "fp16_state":
        state_mode = "fp16"
    elif mode == "int8_state":
        state_mode = "int8"
    elif mode == "bf16_both":
        weight_mode = state_mode = "bf16"
    elif mode == "fp16_both":
        weight_mode = state_mode = "fp16"
    elif mode == "int8_both":
        weight_mode = state_mode = "int8"
    elif mode == "fp32_ref":
        pass
    if weight_mode == "bf16":
        W = W.to(torch.bfloat16).float()
    elif weight_mode == "fp16":
        W = W.half().float()
    elif weight_mode == "int8":
        W = quantize_int8_rows(W)
    outs = []
    for _ in range(horizon):
        if mode == "accum_fp16":
            z = matmul_chunk_acc(h, W0, torch.float16)
        elif mode == "accum_bf16":
            z = matmul_chunk_acc(h, W0, torch.bfloat16)
        else:
            z = h @ W.T
        h = phi(z)
        if state_mode == "bf16":
            h = h.to(torch.bfloat16).float()
        elif state_mode == "fp16":
            h = h.half().float()
        elif state_mode == "int8":
            h = quantize_int8_state(h)
        outs.append((h[:, 12] - h[:, 13]) / SQRT2)
    return torch.stack(outs, dim=1)


def eval_mode(net, base, invvar, split, mode, device):
    u, y = base[split]
    x = draw_input(u, 64, device)
    yt = torch.from_numpy(y).to(device)
    with torch.no_grad():
        out = forward_mode(net, x, mode)
        pred = out[:, [3, 7, 11]]
        nmse = ((pred - yt) ** 2).mean(0) * invvar
    return [float(v) for v in nmse]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--updates", type=int, default=800)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(x) for x in args.seeds.split(",")]
    train_rows = []
    infer_rows = []
    modes = ("fp32_ref", "fp64_ref", "bf16_weights", "fp16_weights", "int8_weights",
             "bf16_state", "fp16_state", "int8_state", "bf16_both", "fp16_both",
             "int8_both", "accum_fp16", "accum_bf16")
    for seed in seeds:
        fp32_state = None
        fp32_base = None
        fp32_inv = None
        for precision in ("fp64", "fp32", "bf16", "fp16"):
            if precision == "bf16" and not torch.cuda.is_bf16_supported():
                continue
            row, state, base, invvar = train_one(precision, seed, args.updates, args.batch, device)
            train_rows.append(row)
            print(f"train_{precision} s{seed}: test={row['test_max_nmse']:.4g} "
                  f"pass={row['pass_test_001']} wall={row['wall_seconds']:.1f}s", flush=True)
            if precision == "fp32":
                fp32_state, fp32_base, fp32_inv = state, base, invvar
        cfg = {"width": 64, "horizon": 16, "times": [3, 7, 11]}
        net = VariantNet({**cfg, "init_seed": 9000 + seed}, device)
        net.load_state_dict(fp32_state)
        net = net.float()
        for mode in modes:
            vn = eval_mode(net, fp32_base, fp32_inv, "val", mode, device)
            tn = eval_mode(net, fp32_base, fp32_inv, "test", mode, device)
            infer_rows.append({
                "mode": mode, "seed": seed,
                "val_max_nmse": max(vn), "test_max_nmse": max(tn),
                "pass_val_001": bool(max(vn) <= 0.01), "pass_test_001": bool(max(tn) <= 0.01),
                "params": 4096, "mac_per_example": 16 * 64 * 64,
            })
            print(f"  infer {mode} s{seed}: test={max(tn):.4g} pass={max(tn) <= 0.01}", flush=True)

    def write_csv(path, rows):
        with path.open("w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader(); wr.writerows(rows)

    write_csv(HERE / "ab16_precision_train_runs.csv", train_rows)
    write_csv(HERE / "ab16_precision_infer_runs.csv", infer_rows)
    train_summary = {}
    for precision in ("fp64", "fp32", "bf16", "fp16"):
        rs = [r for r in train_rows if r["precision"] == precision]
        if not rs:
            continue
        train_summary[f"train_{precision}"] = {
            "n": len(rs),
            "test_max_nmse_mean": float(np.mean([r["test_max_nmse"] for r in rs])),
            "test_max_nmse_std": float(np.std([r["test_max_nmse"] for r in rs], ddof=1)),
            "pass_test_001": sum(bool(r["pass_test_001"]) for r in rs),
            "wall_seconds_mean": float(np.mean([r["wall_seconds"] for r in rs])),
        }
    infer_summary = {}
    for mode in modes:
        rs = [r for r in infer_rows if r["mode"] == mode]
        infer_summary[mode] = {
            "n": len(rs),
            "test_max_nmse_mean": float(np.mean([r["test_max_nmse"] for r in rs])),
            "test_max_nmse_std": float(np.std([r["test_max_nmse"] for r in rs], ddof=1)),
            "pass_test_001": sum(bool(r["pass_test_001"]) for r in rs),
        }
    out = {"study": "arc_ablations_v1_ab16", "seeds": seeds,
           "updates": args.updates, "batch": args.batch,
           "train_summary": train_summary, "infer_summary": infer_summary}
    (HERE / "ab16_precision_summary.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
