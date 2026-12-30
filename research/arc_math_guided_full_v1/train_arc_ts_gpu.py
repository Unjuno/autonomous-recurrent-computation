"""Pure Original ARC on 64MiB TinyStories V2 train prefix, verified GPU backend.

Architecture fixed (arc/core.py); torch backend verified in
arc_language_scale_v1/core_equivalence.json. Task: 16-symbol TinyStories
(top15 train bytes + <unk>), context8 -> next symbol, 64MiB prefix of
TinyStoriesV2-GPT4-train (33,554,432 train windows). Output codebook selectable:
binary4 (4 bits), gray4 (4), ecc8 (8, RM(1,3), dmin4), simplex15 (15, [15,4,8],
dmin8), simplex31 (31, [31,4,16], dmin16), onehot16 (16), ecc8_gray4 (12),
ecc8_simplex15 (23). Input 4-bit code per context token -> 32 coords (rest
zero). Output bits read at columns prep..prep+out_bits-1 (horizon
prep+out_bits). Gaussian-codebook NLL objective
sigma2 = 0.125 * out_bits * sigma_scale. Full epoch = all train windows once
(deterministic permutation, no replacement); batch choices divide 33,554,432.
Primary EMA decay 0.99 plus secondary EMA decay 0.995 tracked for learning-rule
comparison (both fixed external weight averaging; no architecture change).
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "arc_language_scale_v1"))
from tinystories_data_train64 import (  # noqa: E402
    BITS, CTX, N_EVAL, VOCAB, arc_inputs_from_ids, codebook, full_epoch_batches, get_data,
)
from arc_core_torch_fast import rollout_torch, nll_loss_torch  # noqa: E402


USE_BF16 = False


def initial_w(n, seed, mode="orthogonal", scale=1.0):
    if mode == "identity":
        return torch.tensor(np.eye(n, dtype=np.float64) * scale, dtype=torch.float32)
    rng = np.random.default_rng(seed + 1000)
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    w = q * np.where(np.diag(r) >= 0, 1.0, -1.0)
    if mode == "orthogonal":
        return torch.tensor(w * scale, dtype=torch.float32)
    if mode == "neutral12":
        keep = [i for i in range(n) if i not in (12, 13)]
        w2 = np.zeros((n, n), dtype=np.float64)
        w2[np.ix_(keep, keep)] = w[np.ix_(keep, keep)]
        w2[12, 12] = 0.5; w2[12, 13] = -0.5
        w2[13, 12] = -0.5; w2[13, 13] = 0.5
        return torch.tensor(w2 * scale, dtype=torch.float32)
    raise ValueError(mode)


def manual_adamw_step(p, m, v, step_t, b1p, b2p, lr_t, beta1=0.9, beta2=0.999,
                      eps=1e-8, wd=0.01):
    step_t.add_(1.0)
    b1p.mul_(beta1)
    b2p.mul_(beta2)
    bc1 = 1.0 - b1p
    bc2 = 1.0 - b2p
    denom_bc2 = torch.sqrt(bc2)
    step_scale = lr_t / bc1
    g = p.grad
    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
    denom = v.sqrt() / denom_bc2 + eps
    p.mul_(1.0 - wd * lr_t)
    p.sub_((m / denom) * step_scale)


def eval_model(w, x, y, times_t, codes_t, sigma2, n_steps):
    with torch.no_grad():
        out = rollout_torch(x, w, n_steps)[:, times_t]
        d2 = ((out[:, None, :] - codes_t[None, :, :]) ** 2).sum(-1)
        logits = -d2 / (2.0 * sigma2)
        loss = torch.logsumexp(logits, dim=1) - logits[torch.arange(len(y), device=y.device), y]
        ce = float(loss.mean().item())
        tok = float((logits.argmax(dim=1) == y).float().mean().item())
    return ce / math.log(2.0), tok


def run_one(width, seed, batch, max_updates, prep, scheme, lr_hi, lr_lo, wd,
            curriculum_fraction, order, sigma_scale, save_weights, tag, device,
            init_mode="orthogonal", init_scale=1.0, orth_penalty=0.0):
    d = get_data()
    tr_ids = torch.tensor(d["train"]["x_ids"].astype(np.int8), dtype=torch.int8, device=device)
    tr_y_np = d["train"]["y_ids"].astype(np.int64)
    tr_y = torch.tensor(d["train"]["y_ids"].astype(np.int8), dtype=torch.int8, device=device)
    ntr = len(tr_y_np)
    batches, total_updates = full_epoch_batches(seed, batch, max_updates)
    if order == "freq_first":
        counts = np.bincount(tr_y_np, minlength=VOCAB)
        # Sort windows by descending target frequency (stable tie by position);
        # full epoch still sees every window exactly once.
        ord_idx = np.argsort(-counts[tr_y_np], kind="stable")
        updates = total_updates
        if updates * batch == ntr:
            use = ord_idx
        else:
            use = ord_idx[: updates * batch]
        batches = use.reshape(updates, batch).astype(np.int64)
    updates = total_updates
    idx_gpu = torch.tensor(batches, dtype=torch.long, device=device)
    xval = torch.tensor(arc_inputs_from_ids(d["val_eval"]["x_ids"], width), dtype=torch.float32, device=device)
    yval = torch.tensor(d["val_eval"]["y_ids"].astype(np.int64), dtype=torch.long, device=device)
    xte = torch.tensor(arc_inputs_from_ids(d["test_eval"]["x_ids"], width), dtype=torch.float32, device=device)
    yte = torch.tensor(d["test_eval"]["y_ids"].astype(np.int64), dtype=torch.long, device=device)
    codes_np = codebook(scheme)
    out_bits = codes_np.shape[1]
    sigma2 = 0.125 * out_bits * sigma_scale
    times = list(range(prep, prep + out_bits))
    horizon = prep + out_bits
    times_t = torch.tensor(times, dtype=torch.long, device=device)
    codes_t = torch.tensor(codes_np, dtype=torch.float32, device=device)
    bit_shifts = torch.arange(4, device=device, dtype=torch.long)
    in_bits = CTX * BITS
    w = torch.nn.Parameter(initial_w(width, seed, init_mode, init_scale).to(device))
    eye_t = torch.eye(width, device=device) if orth_penalty > 0 else None
    saved_w = w.detach().clone()
    w.grad = torch.zeros_like(w)
    m = torch.zeros_like(w)
    v = torch.zeros_like(w)
    ema = w.detach().clone()
    ema995 = w.detach().clone()
    step_t = torch.zeros((), device=device)
    b1p = torch.ones((), device=device)
    b2p = torch.ones((), device=device)
    lr_t = torch.zeros((), device=device)
    clip_t = torch.tensor(1.0, device=device)
    sx_ids = torch.zeros((batch, CTX), dtype=torch.long, device=device)
    sy = torch.zeros((batch,), dtype=torch.long, device=device)
    xbuf = torch.zeros((batch, width), dtype=torch.float32, device=device)
    ctx_mask = torch.ones((1, in_bits), dtype=torch.float32, device=device)
    cur_steps = int(round(curriculum_fraction * updates))
    if cur_steps > 0:
        ctx_mask[:, : in_bits // 2] = 0.0

    def train_ops():
        w.grad.zero_()
        bits = (((sx_ids.unsqueeze(-1) >> bit_shifts) & 1).to(torch.float32) * 2.0 - 1.0).reshape(batch, in_bits)
        xbuf.zero_()
        xbuf[:, :in_bits].copy_(bits * ctx_mask)
        if USE_BF16:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = nll_loss_torch(xbuf, w, sy, times_t, codes_t, sigma2=sigma2, n_steps=horizon)
        else:
            loss = nll_loss_torch(xbuf, w, sy, times_t, codes_t, sigma2=sigma2, n_steps=horizon)
        loss.backward()
        if orth_penalty > 0:
            w.grad.add_((w @ w.T - eye_t) @ w, alpha=4.0 * orth_penalty / width)
        sq = w.grad.pow(2).sum()
        coef = torch.clamp(clip_t / (torch.sqrt(sq) + 1e-6), max=1.0)
        w.grad.mul_(coef)
        with torch.no_grad():
            manual_adamw_step(w, m, v, step_t, b1p, b2p, lr_t, wd=wd)
            ema.mul_(0.99).add_(w.detach(), alpha=0.01)
            ema995.mul_(0.995).add_(w.detach(), alpha=0.005)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            train_ops()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    with torch.no_grad():
        w.copy_(saved_w)
    w.grad.zero_()
    m.zero_(); v.zero_(); ema.copy_(w.detach()); ema995.copy_(w.detach())
    step_t.zero_(); b1p.fill_(1.0); b2p.fill_(1.0); lr_t.fill_(float(lr_hi))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        train_ops()
    curve = []
    t0 = time.perf_counter()
    ckpt_every = max(1, updates // 5)
    for step in range(updates):
        idx = idx_gpu[step]
        sx_ids.copy_(tr_ids[idx].long())
        sy.copy_(tr_y[idx].long())
        frac = step / max(1, updates - 1)
        lr = lr_lo + (lr_hi - lr_lo) * 0.5 * (1.0 + math.cos(math.pi * frac))
        lr_t.fill_(float(lr))
        if cur_steps > 0 and step == cur_steps:
            ctx_mask.fill_(1.0)
        graph.replay()
        if (step + 1) % ckpt_every == 0 or step == 0:
            vbpc, vtok = eval_model(w, xval, yval, times_t, codes_t, sigma2, horizon)
            curve.append([step + 1, vtok, vbpc])
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    row = {
        "model": f"ARC_N{width}_{scheme}_prep{prep}_b{batch}" + (f"_cur{curriculum_fraction:g}" if cur_steps else "") + (f"_{order}" if order != "shuffled" else ""),
        "width": width, "seed": seed, "codebook": scheme, "out_bits": out_bits,
        "prep_steps": prep, "horizon": horizon, "times_zero_based": json.dumps(times),
        "context": CTX, "batch": batch, "updates": updates,
        "epoch_windows": updates * batch, "full_epoch": bool(updates * batch == ntr),
        "curriculum_fraction": curriculum_fraction, "order": order,
        "lr_hi": lr_hi, "lr_lo": lr_lo, "wd": wd, "sigma_scale": sigma_scale, "sigma2": sigma2,
        "init_mode": init_mode, "init_scale": init_scale, "orth_penalty": orth_penalty,
        "params": width * width, "mac_per_prediction": horizon * width * width,
        "wall_seconds": wall, "device": str(device),
    }
    for tagw, wv in (("raw", w), ("ema099", ema), ("ema0995", ema995)):
        vbpc, vtok = eval_model(wv, xval, yval, times_t, codes_t, sigma2, horizon)
        tbpc, ttok = eval_model(wv, xte, yte, times_t, codes_t, sigma2, horizon)
        row[f"{tagw}_val_token_acc"] = vtok
        row[f"{tagw}_val_bpc"] = vbpc
        row[f"{tagw}_test_token_acc"] = ttok
        row[f"{tagw}_test_bpc"] = tbpc
    if save_weights:
        wdir = HERE / "weights"
        wdir.mkdir(exist_ok=True)
        torch.save({"raw": w.detach().cpu(), "ema": ema.detach().cpu(),
                    "ema995": ema995.detach().cpu(), "width": width,
                    "prep": prep, "codebook": scheme, "out_bits": out_bits},
                   wdir / f"{tag}_arc_N{width}_s{seed}.pt")
    return row, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="256")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--max-updates", type=int, default=0)
    ap.add_argument("--prep", type=int, default=4)
    ap.add_argument("--codebook", default="binary4")
    ap.add_argument("--lr-hi", type=float, default=0.001)
    ap.add_argument("--lr-lo", type=float, default=0.0001)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--sigma-scale", type=float, default=1.0)
    ap.add_argument("--init", choices=["orthogonal", "identity", "neutral12"], default="orthogonal")
    ap.add_argument("--init-scale", type=float, default=1.0)
    ap.add_argument("--orth-penalty", type=float, default=0.0)
    ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--curriculum-fraction", type=float, default=0.0)
    ap.add_argument("--order", choices=["shuffled", "freq_first"], default="shuffled")
    ap.add_argument("--save-weights", action="store_true")
    ap.add_argument("--tag", default="ts_main")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    global USE_BF16
    USE_BF16 = bool(args.bf16)
    device = torch.device("cuda")
    widths = [int(x) for x in args.widths.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    max_updates = args.max_updates if args.max_updates > 0 else None
    rows, curves = [], []
    for w in widths:
        for s in seeds:
            row, curve = run_one(w, s, args.batch, max_updates, args.prep, args.codebook,
                                 args.lr_hi, args.lr_lo, args.wd, args.curriculum_fraction,
                                 args.order, args.sigma_scale, args.save_weights, args.tag, device,
                                 init_mode=args.init, init_scale=args.init_scale,
                                 orth_penalty=args.orth_penalty)
            rows.append(row)
            curves.append({"model": row["model"], "width": w, "seed": s, "curve": curve})
            print(f"{row['model']} s{s}: tok={row['raw_test_token_acc']:.4f} "
                  f"ema={row['ema099_test_token_acc']:.4f} bpc={row['raw_test_bpc']:.4f} "
                  f"updates={row['updates']} wall={row['wall_seconds']:.1f}s", flush=True)
    rows.sort(key=lambda r: (r["width"], r["seed"]))
    with open(HERE / f"arc_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for w in widths:
        rs = [r for r in rows if r["width"] == w]
        c = {"n": len(rs), "params": w * w,
             "mac_per_prediction": rs[0]["mac_per_prediction"],
             "codebook": args.codebook, "out_bits": rs[0]["out_bits"],
             "prep_steps": args.prep, "horizon": rs[0]["horizon"], "batch": args.batch,
             "updates": rs[0]["updates"], "epoch_windows": rs[0]["epoch_windows"],
             "full_epoch": rs[0]["full_epoch"],
             "curriculum_fraction": args.curriculum_fraction, "order": args.order,
             "lr_hi": args.lr_hi, "lr_lo": args.lr_lo, "sigma_scale": args.sigma_scale,
             "init_mode": args.init, "init_scale": args.init_scale, "orth_penalty": args.orth_penalty}
        for tag in ("raw", "ema099", "ema0995"):
            for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc"):
                vals = [r[f"{tag}_{metric}"] for r in rs]
                c[f"{tag}_{metric}_mean"] = float(np.mean(vals))
                c[f"{tag}_{metric}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                c[f"{tag}_{metric}_median"] = float(np.median(vals))
        c["ema_paired_wins_test_tok"] = sum(
            r["ema099_test_token_acc"] > r["raw_test_token_acc"] for r in rs)
        c["ema_paired_wins_test_bpc"] = sum(
            r["ema099_test_bpc"] < r["raw_test_bpc"] for r in rs)
        c["ema995_paired_wins_test_tok"] = sum(
            r["ema0995_test_token_acc"] > r["raw_test_token_acc"] for r in rs)
        c["ema995_paired_wins_test_bpc"] = sum(
            r["ema0995_test_bpc"] < r["raw_test_bpc"] for r in rs)
        c["ema0995_vs_ema099_test_tok_wins"] = sum(
            r["ema0995_test_token_acc"] > r["ema099_test_token_acc"] for r in rs)
        c["ema0995_vs_ema099_test_bpc_wins"] = sum(
            r["ema0995_test_bpc"] < r["ema099_test_bpc"] for r in rs)
        summary[str(w)] = c
    out = {
        "study": "arc_math_guided_full_v1",
        "description": f"Pure Original ARC on 64MiB TinyStories V2 train prefix full-epoch training; width={widths}, seeds={seeds}, batch={args.batch}, updates={rows[0]['updates']}, full_epoch={rows[0]['full_epoch']}, codebook={args.codebook} ({rows[0]['out_bits']} bits), prep={args.prep}, horizon={rows[0]['horizon']}, curriculum_fraction={args.curriculum_fraction}, order={args.order}, sigma_scale={args.sigma_scale}, init={args.init}, init_scale={args.init_scale}, orth_penalty={args.orth_penalty}, lr={args.lr_hi}->{args.lr_lo}, raw vs EMA099 vs EMA0995.",
        "widths": widths, "seeds": seeds, "batch": args.batch,
        "updates": rows[0]["updates"], "full_epoch": rows[0]["full_epoch"],
        "codebook": args.codebook, "out_bits": rows[0]["out_bits"],
        "prep_steps": args.prep, "horizon": rows[0]["horizon"],
        "curriculum_fraction": args.curriculum_fraction, "order": args.order,
        "lr_hi": args.lr_hi, "lr_lo": args.lr_lo, "wd": args.wd, "sigma_scale": args.sigma_scale,
        "summary": summary,
        "limits": "Derived 64MiB TinyStories V2 train-prefix math-guided initialization/spectral-regularizer full-epoch follow-up; fixed 4-bit input / fixed output code interface; verified exact fast torch backend; reduced 16-symbol alphabet; not full 2GB train corpus or frontier claim.",
    }
    (HERE / f"arc_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (HERE / f"arc_{args.tag}_curves.json").write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
