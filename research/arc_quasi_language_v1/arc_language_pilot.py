"""Pure Original ARC quasi-language pilot: 16-symbol TinyShakespeare next-symbol.

Frozen arc/core.py (fixed piecewise-quadratic activation, one dense shared W,
fixed differential readout, one-shot input, no learned embedding/head).
Fixed external interface: context of 4 tokens encoded as 16 bipolar bits in
initial coords 0..15 (rest zero); next-token 4-bit code read at 4 update
columns 0..3; nearest-code decoding. Targets trained by MSE bit loss.
Widths 64/128/256, 3 seeds, 6000 AdamW updates with cosine lr, batch 32 FP64.
Evaluates raw and EMA(0.99) weights and saves final weights for CPU speed bench.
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
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from arc.core import adam_update, loss_grad, rollout, AdamState  # noqa: E402
SQRT2 = math.sqrt(2.0)
from language_data import (  # noqa: E402
    BITS, CTX, N_EVAL, VOCAB, arc_inputs_from_ids, arc_targets_from_ids,
    bits_for_ids, get_data,
)

STEPS = BITS
TIMES = np.arange(STEPS)
CODES = bits_for_ids(np.arange(VOCAB))  # (16,4)
BATCH = 32


def initial_w(n, seed):
    rng = np.random.default_rng(seed + 1000)
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    return q * np.where(np.diag(r) >= 0, 1.0, -1.0)


def nll_loss_grad(x, y_idx, w, sigma2=0.5):
    """Training-only Gaussian-codebook NLL loss/gradient for frozen ARC.

    Forward/BPTT dynamics are identical to arc.core.rollout; only the readout
    loss at times 0..3 is NLL over fixed 4-bit token codes instead of MSE.
    """
    pred, hs, ds = rollout(x, w, STEPS, keep=True)
    o = pred[:, TIMES]
    d2 = ((o[:, None, :] - CODES[None, :, :]) ** 2).sum(-1)
    logits = -d2 / (2.0 * sigma2)
    logits = logits - logits.max(axis=1, keepdims=True)
    ex = np.exp(logits)
    p = ex / ex.sum(axis=1, keepdims=True)
    loss = float(-np.mean(np.log(np.maximum(p[np.arange(len(y_idx)), y_idx], 1e-300))))
    target = CODES[y_idx]
    pred_mean = p @ CODES
    delta_o = (pred_mean - target) / (sigma2 * len(y_idx))
    direct = np.zeros_like(pred)
    direct[:, TIMES] = delta_o / SQRT2
    g = np.zeros_like(w)
    adj = np.zeros_like(x)
    for j in range(STEPS - 1, -1, -1):
        adj[:, 12] += direct[:, j]
        adj[:, 13] -= direct[:, j]
        dz = adj * ds[j]
        g += dz.T @ hs[j]
        adj = dz @ w
    return loss, g


def eval_arc(x, y_idx, y_code, w):
    pred = rollout(x, w, STEPS)[:, TIMES]
    bit_mse = float(np.mean((pred - y_code) ** 2))
    d2 = ((pred[:, None, :] - CODES[None, :, :]) ** 2).sum(-1)
    dec = np.argmin(d2, axis=1)
    tok = float(np.mean(dec == y_idx))
    logits = -d2 / (2.0 * 0.5)
    logits = logits - logits.max(axis=1, keepdims=True)
    logp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    bpc = float(-np.mean(logp[np.arange(len(y_idx)), y_idx]) / math.log(2.0))
    return bit_mse, tok, bpc


def run_one(job):
    width, seed, updates, lr_hi, lr_lo, wd, objective, ckpt_every, save_weights = job
    d = get_data()
    tr_x_ids = d["train"]["x_ids"]
    tr_y_ids = d["train"]["y_ids"]
    ntr = len(tr_y_ids)
    xv = arc_inputs_from_ids(d["val_eval"]["x_ids"], width)
    yv_idx = d["val_eval"]["y_ids"].astype(np.int64)
    yv_code = arc_targets_from_ids(yv_idx)
    xt = arc_inputs_from_ids(d["test_eval"]["x_ids"], width)
    yt_idx = d["test_eval"]["y_ids"].astype(np.int64)
    yt_code = arc_targets_from_ids(yt_idx)
    w = initial_w(width, seed)
    ema = w.copy()
    opt = AdamState.zeros(w)
    rng_b = np.random.default_rng(seed + 1)
    batch_idx = [rng_b.integers(0, ntr, BATCH) for _ in range(updates)]
    iv = np.ones(STEPS)
    curve = []
    t0 = time.perf_counter()
    for step in range(updates):
        idx = batch_idx[step]
        xb = arc_inputs_from_ids(tr_x_ids[idx], width)
        if objective == "nll":
            _, g = nll_loss_grad(xb, tr_y_ids[idx].astype(np.int64), w, sigma2=0.5)
        else:
            yb = arc_targets_from_ids(tr_y_ids[idx])
            _, g = loss_grad(xb, yb, w, STEPS, TIMES, iv)
        frac = step / max(1, updates - 1)
        lr = lr_lo + (lr_hi - lr_lo) * 0.5 * (1.0 + math.cos(math.pi * frac))
        if wd > 0:
            w = w * (1.0 - lr * wd)
        w, opt = adam_update(w, opt, g, lr=lr, clip=1.0)
        ema = 0.99 * ema + 0.01 * w
        if (step + 1) % ckpt_every == 0 or step == 0:
            _, vt, vb = eval_arc(xv, yv_idx, yv_code, w)
            curve.append([step + 1, vt, vb])
    wall = time.perf_counter() - t0
    row = {
        "model": f"ARC_N{width}", "width": width, "seed": seed, "updates": updates,
        "lr_hi": lr_hi, "lr_lo": lr_lo, "wd": wd, "objective": objective,
        "batch": BATCH,
        "params": width * width, "mac_per_prediction": STEPS * width * width,
        "wall_seconds": wall,
    }
    for tag, wv in (("raw", w), ("ema099", ema)):
        vbm, vtok, vbpc = eval_arc(xv, yv_idx, yv_code, wv)
        tbm, ttok, tbpc = eval_arc(xt, yt_idx, yt_code, wv)
        row[f"{tag}_val_bit_mse"] = vbm
        row[f"{tag}_val_token_acc"] = vtok
        row[f"{tag}_val_bpc"] = vbpc
        row[f"{tag}_test_bit_mse"] = tbm
        row[f"{tag}_test_token_acc"] = ttok
        row[f"{tag}_test_bpc"] = tbpc
    if save_weights:
        wdir = HERE / "weights"
        wdir.mkdir(exist_ok=True)
        np.savez_compressed(wdir / f"arc_N{width}_s{seed}.npz", w=w.astype(np.float32), ema=ema.astype(np.float32))
    return row, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="64,128,256")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--updates", type=int, default=6000)
    ap.add_argument("--lr-hi", type=float, default=0.003)
    ap.add_argument("--lr-lo", type=float, default=0.0003)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--objective", choices=["mse", "nll"], default="nll")
    ap.add_argument("--checkpoint-every", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--save-weights", action="store_true")
    ap.add_argument("--tag", default="arc_lang_v1")
    args = ap.parse_args()
    widths = [int(x) for x in args.widths.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    jobs = [(w, s, args.updates, args.lr_hi, args.lr_lo, args.wd, args.objective,
             args.checkpoint_every, args.save_weights)
            for w in widths for s in seeds]
    rows, curves = [], []
    with Pool(args.workers) as pool:
        for row, curve in pool.imap_unordered(run_one, jobs):
            rows.append(row)
            curves.append({"model": row["model"], "width": row["width"],
                           "seed": row["seed"], "curve": curve})
            print(f"{row['model']} s{row['seed']}: val_tok={row['raw_val_token_acc']:.4f} "
                  f"test_tok={row['raw_test_token_acc']:.4f} ema_test={row['ema099_test_token_acc']:.4f} "
                  f"bpc={row['raw_test_bpc']:.4f} ema_bpc={row['ema099_test_bpc']:.4f} "
                  f"wall={row['wall_seconds']:.1f}s", flush=True)
    rows.sort(key=lambda r: (r["width"], r["seed"]))
    with open(HERE / f"arc_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for w in widths:
        rs = [r for r in rows if r["width"] == w]
        c = {"n": len(rs), "params": w * w, "mac_per_prediction": STEPS * w * w}
        for tag in ("raw", "ema099"):
            for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc", "test_bit_mse"):
                vals = [r[f"{tag}_{metric}"] for r in rs]
                c[f"{tag}_{metric}_mean"] = float(np.mean(vals))
                c[f"{tag}_{metric}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                c[f"{tag}_{metric}_median"] = float(np.median(vals))
        c["ema_paired_wins_test_tok"] = sum(
            r["ema099_test_token_acc"] > r["raw_test_token_acc"] for r in rs)
        c["ema_paired_wins_test_bpc"] = sum(
            r["ema099_test_bpc"] < r["raw_test_bpc"] for r in rs)
        summary[str(w)] = c
    out = {
        "study": "arc_quasi_language_v1",
        "description": f"Pure Original ARC 16-symbol TinyShakespeare context4 next-symbol prediction; widths {widths}, {len(seeds)} seeds, {args.updates} AdamW+cosine updates, {args.objective} 4-bit loss; raw vs EMA99.",
        "widths": widths, "seeds": seeds, "updates": args.updates,
        "lr_hi": args.lr_hi, "lr_lo": args.lr_lo, "wd": args.wd,
        "objective": args.objective,
        "batch": BATCH, "context": CTX, "bits": BITS, "vocab": VOCAB,
        "n_eval": N_EVAL, "summary": summary,
        "limits": "Derived quasi-language pilot; 16-symbol TinyShakespeare, fixed bit-code interface, 3 seeds, CPU FP64; no frontier/TinyStories claim.",
    }
    (HERE / f"arc_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (HERE / f"arc_{args.tag}_curves.json").write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
