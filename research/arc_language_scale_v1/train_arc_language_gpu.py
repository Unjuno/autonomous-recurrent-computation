"""Pure Original ARC quasi-language context8 trainer (verified GPU backend).

Architecture unchanged from arc/core.py; uses verified GPU implementation
(arc_core_torch.py, equivalence checked to ~1e-15 in float64). Task:
16-symbol TinyShakespeare context8 ((top15 + <unk>) -> next symbol), fixed
4-bit input/output code. Input bits = 8 tokens * 4 bits = 32 coords (rest zero).
Output 4 bits read at columns prep..prep+3 (horizon prep+4). Gaussian-codebook
NLL objective. Options: prep (horizon/prep), curriculum_steps (zero first half
context for early updates), EMA0.99 tracking, widths, seeds, updates, batch.
CUDA-graph replay merges forward/backward/clip/AdamW/EMA into one replay.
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from language_data_ctx8 import (  # noqa: E402
    BITS, CTX, N_EVAL, VOCAB, arc_inputs_from_ids, bits_for_ids, get_data,
)
from arc_core_torch import rollout_torch, nll_loss_torch  # noqa: E402

BATCH_DEFAULT = 32


def orthogonal_init_torch(n, seed):
    rng = np.random.default_rng(seed + 1000)
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    w = q * np.where(np.diag(r) >= 0, 1.0, -1.0)
    return torch.tensor(w, dtype=torch.float32)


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


def eval_model(w, x, y, times_t, codes_t, sigma2=0.5):
    with torch.no_grad():
        out = rollout_torch(x, w, int(times_t.max().item()) + 1)[:, times_t]
        d2 = ((out[:, None, :] - codes_t[None, :, :]) ** 2).sum(-1)
        logits = -d2 / (2.0 * sigma2)
        loss = torch.logsumexp(logits, dim=1) - logits[torch.arange(len(y), device=y.device), y]
        ce = float(loss.mean().item())
        pred = logits.argmax(dim=1)
        tok = float((pred == y).float().mean().item())
    return ce / math.log(2.0), tok


def run_one(width, seed, updates, batch, prep, curriculum_steps, lr_hi, lr_lo, wd,
            save_weights, tag, device):
    d = get_data()
    tr_ids = torch.tensor(d["train"]["x_ids"].astype(np.int64), dtype=torch.long, device=device)
    tr_y = torch.tensor(d["train"]["y_ids"].astype(np.int64), dtype=torch.long, device=device)
    ntr = len(tr_y)
    rng = np.random.default_rng(seed + 1)
    idx_np = np.stack([rng.integers(0, ntr, batch) for _ in range(updates)])
    idx_gpu = torch.tensor(idx_np, dtype=torch.long, device=device)
    xval = torch.tensor(arc_inputs_from_ids(d["val_eval"]["x_ids"], width), dtype=torch.float32, device=device)
    yval = torch.tensor(d["val_eval"]["y_ids"].astype(np.int64), dtype=torch.long, device=device)
    xte = torch.tensor(arc_inputs_from_ids(d["test_eval"]["x_ids"], width), dtype=torch.float32, device=device)
    yte = torch.tensor(d["test_eval"]["y_ids"].astype(np.int64), dtype=torch.long, device=device)
    times = list(range(prep, prep + BITS))
    horizon = prep + BITS
    times_t = torch.tensor(times, dtype=torch.long, device=device)
    codes_t = torch.tensor(bits_for_ids(np.arange(VOCAB)), dtype=torch.float32, device=device)
    bit_shifts = torch.arange(BITS, device=device, dtype=torch.long)
    in_bits = CTX * BITS

    w = torch.nn.Parameter(orthogonal_init_torch(width, seed).to(device))
    saved_w = w.detach().clone()
    w.grad = torch.zeros_like(w)
    m = torch.zeros_like(w)
    v = torch.zeros_like(w)
    ema = w.detach().clone()
    step_t = torch.zeros((), device=device)
    b1p = torch.ones((), device=device)
    b2p = torch.ones((), device=device)
    lr_t = torch.zeros((), device=device)
    clip_t = torch.tensor(1.0, device=device)
    sx_ids = torch.zeros((batch, CTX), dtype=torch.long, device=device)
    sy = torch.zeros((batch,), dtype=torch.long, device=device)
    xbuf = torch.zeros((batch, width), dtype=torch.float32, device=device)
    ctx_mask = torch.ones((1, in_bits), dtype=torch.float32, device=device)
    if curriculum_steps > 0:
        ctx_mask[:, : in_bits // 2] = 0.0

    def train_ops():
        w.grad.zero_()
        bits = (((sx_ids.unsqueeze(-1) >> bit_shifts) & 1).to(torch.float32) * 2.0 - 1.0).reshape(batch, in_bits)
        xbuf.zero_()
        xbuf[:, :in_bits].copy_(bits * ctx_mask)
        loss = nll_loss_torch(xbuf, w, sy, times_t, codes_t, sigma2=0.5, n_steps=horizon)
        loss.backward()
        sq = w.grad.pow(2).sum()
        coef = torch.clamp(clip_t / (torch.sqrt(sq) + 1e-6), max=1.0)
        w.grad.mul_(coef)
        with torch.no_grad():
            manual_adamw_step(w, m, v, step_t, b1p, b2p, lr_t, wd=wd)
            ema.mul_(0.99).add_(w.detach(), alpha=0.01)

    # Warmup on side stream, then restore initial weights/states before capture.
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
    m.zero_(); v.zero_(); ema.copy_(w.detach())
    step_t.zero_(); b1p.fill_(1.0); b2p.fill_(1.0); lr_t.fill_(float(lr_hi))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        train_ops()

    curve = []
    t0 = time.perf_counter()
    for step in range(updates):
        idx = idx_gpu[step]
        sx_ids.copy_(tr_ids[idx])
        sy.copy_(tr_y[idx])
        frac = step / max(1, updates - 1)
        lr = lr_lo + (lr_hi - lr_lo) * 0.5 * (1.0 + math.cos(math.pi * frac))
        lr_t.fill_(float(lr))
        if curriculum_steps > 0 and step == curriculum_steps:
            ctx_mask.fill_(1.0)
        graph.replay()
        if (step + 1) % 1000 == 0 or step == 0:
            vbpc, vtok = eval_model(w, xval, yval, times_t, codes_t)
            curve.append([step + 1, vtok, vbpc])
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0

    row = {
        "model": f"ARC_N{width}_prep{prep}" + (f"_cur{curriculum_steps}" if curriculum_steps else ""),
        "width": width, "seed": seed, "context": CTX, "prep_steps": prep,
        "horizon": horizon, "times_zero_based": json.dumps(times),
        "updates": updates, "batch": batch, "lr_hi": lr_hi, "lr_lo": lr_lo, "wd": wd,
        "objective": "nll_sigma2_0.5", "curriculum_steps": curriculum_steps,
        "params": width * width, "mac_per_prediction": horizon * width * width,
        "wall_seconds": wall, "device": str(device), "backend": "torch_cuda_graph",
    }
    for tagw, wv in (("raw", w), ("ema099", ema)):
        vbpc, vtok = eval_model(wv, xval, yval, times_t, codes_t)
        tbpc, ttok = eval_model(wv, xte, yte, times_t, codes_t)
        row[f"{tagw}_val_token_acc"] = vtok
        row[f"{tagw}_val_bpc"] = vbpc
        row[f"{tagw}_test_token_acc"] = ttok
        row[f"{tagw}_test_bpc"] = tbpc
    if save_weights:
        wdir = HERE / "weights"
        wdir.mkdir(exist_ok=True)
        torch.save({"raw": w.detach().cpu(), "ema": ema.detach().cpu(),
                    "width": width, "prep": prep},
                   wdir / f"{tag}_arc_N{width}_prep{prep}_s{seed}.pt")
    return row, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="64,128,256,512")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--updates", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=BATCH_DEFAULT)
    ap.add_argument("--prep", type=int, default=4)
    ap.add_argument("--curriculum-steps", type=int, default=0)
    ap.add_argument("--lr-hi", type=float, default=0.003)
    ap.add_argument("--lr-lo", type=float, default=0.0003)
    ap.add_argument("--lr-hi-by-width", default="")
    ap.add_argument("--lr-lo-by-width", default="")
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--save-weights", action="store_true")
    ap.add_argument("--tag", default="ctx8_prep4")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for CUDA-graph ARC trainer")
    device = torch.device("cuda")
    widths = [int(x) for x in args.widths.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    if args.lr_hi_by_width:
        vals = [float(x) for x in args.lr_hi_by_width.split(",")]
        assert len(vals) == len(widths)
        lr_hi_map = {w: v for w, v in zip(widths, vals)}
    else:
        lr_hi_map = {w: args.lr_hi for w in widths}
    if args.lr_lo_by_width:
        vals = [float(x) for x in args.lr_lo_by_width.split(",")]
        assert len(vals) == len(widths)
        lr_lo_map = {w: v for w, v in zip(widths, vals)}
    else:
        lr_lo_map = {w: args.lr_lo for w in widths}
    rows, curves = [], []
    for w in widths:
        for s in seeds:
            row, curve = run_one(w, s, args.updates, args.batch, args.prep,
                                 args.curriculum_steps, lr_hi_map[w], lr_lo_map[w], args.wd,
                                 args.save_weights, args.tag, device)
            rows.append(row)
            curves.append({"model": row["model"], "width": w, "seed": s, "curve": curve})
            print(f"{row['model']} s{s}: val_tok={row['raw_val_token_acc']:.4f} "
                  f"test_tok={row['raw_test_token_acc']:.4f} ema_tok={row['ema099_test_token_acc']:.4f} "
                  f"test_bpc={row['raw_test_bpc']:.4f} ema_bpc={row['ema099_test_bpc']:.4f} "
                  f"wall={row['wall_seconds']:.1f}s", flush=True)
    rows.sort(key=lambda r: (r["width"], r["seed"]))
    with open(HERE / f"arc_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for w in widths:
        rs = [r for r in rows if r["width"] == w]
        c = {"n": len(rs), "params": w * w,
             "mac_per_prediction": (args.prep + BITS) * w * w,
             "prep_steps": args.prep, "updates": args.updates, "batch": args.batch,
             "curriculum_steps": args.curriculum_steps,
             "lr_hi": lr_hi_map[w], "lr_lo": lr_lo_map[w]}
        for tag in ("raw", "ema099"):
            for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc"):
                vals = [r[f"{tag}_{metric}"] for r in rs]
                c[f"{tag}_{metric}_mean"] = float(np.mean(vals))
                c[f"{tag}_{metric}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                c[f"{tag}_{metric}_median"] = float(np.median(vals))
            c[f"{tag}_min_test_bpc"] = float(np.min([r[f"{tag}_test_bpc"] for r in rs]))
            c[f"{tag}_max_test_bpc"] = float(np.max([r[f"{tag}_test_bpc"] for r in rs]))
        c["ema_paired_wins_test_tok"] = sum(
            r["ema099_test_token_acc"] > r["raw_test_token_acc"] for r in rs)
        c["ema_paired_wins_test_bpc"] = sum(
            r["ema099_test_bpc"] < r["raw_test_bpc"] for r in rs)
        summary[str(w)] = c
    out = {
        "study": "arc_language_scale_ctx8_v1",
        "description": f"Pure Original ARC context8 (16-symbol TinyShakespeare top15+unk) GPU-verified training; prep={args.prep}, "
                       f"updates={args.updates}, batch={args.batch}, curriculum_steps={args.curriculum_steps}, widths={widths}, seeds={seeds}, NLL objective, raw vs EMA099.",
        "widths": widths, "seeds": seeds, "updates": args.updates, "batch": args.batch,
        "context": CTX, "bits": BITS, "vocab": VOCAB, "prep_steps": args.prep,
        "horizon": args.prep + BITS, "curriculum_steps": args.curriculum_steps,
        "lr_hi_by_width": lr_hi_map, "lr_lo_by_width": lr_lo_map, "wd": args.wd,
        "n_eval": N_EVAL, "summary": summary,
        "limits": "Derived quasi-language scaling pilot; fixed external 4-bit interface; GPU-verified torch backend for frozen Original ARC architecture; not literal TinyStories/frontier claim.",
    }
    (HERE / f"arc_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (HERE / f"arc_{args.tag}_curves.json").write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
