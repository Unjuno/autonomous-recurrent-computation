"""Causal Transformer baselines for the 16-symbol TinyShakespeare pilot.

TinyStories-style GPT block (token+position embeddings, pre-LN causal
self-attention, GELU MLP, final LN, untied vocabulary head) with matched
configs for ARC widths 64/128/256 plus a larger 3.1x-budget strong reference.
Same context4 windows, train split, batch-index streams, 6000 updates, batch32,
AdamW wd0.01 + cosine lr3e-3->3e-4 as the pure Original ARC pilot.
Cross-entropy next-symbol objective; CUDA-graph replay trainer. Derived
baseline; not Original ARC and not literal TinyStories checkpoint.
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
sys.path.insert(0, str(HERE))
from language_data import CTX, VOCAB, get_data  # noqa: E402

BATCH = 32
CONFIGS = {
    "TF_match_N64": {"d": 10, "heads": 2, "layers": 3, "ff": 40, "arc_width": 64},
    "TF_match_N128": {"d": 18, "heads": 2, "layers": 4, "ff": 72, "arc_width": 128},
    "TF_match_N256": {"d": 36, "heads": 4, "layers": 6, "ff": 72, "arc_width": 256},
    "TF_strong_d64L4": {"d": 64, "heads": 4, "layers": 4, "ff": 256, "arc_width": None},
}


class Block(nn.Module):
    def __init__(self, d, heads, ff):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp1 = nn.Linear(d, ff)
        self.mlp2 = nn.Linear(ff, d)

    def forward(self, h, mask):
        B, L, d = h.shape
        a = self.ln1(h)
        qkv = self.qkv(a).reshape(B, L, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hd)
        scores = scores + mask
        attn = torch.softmax(scores, dim=-1)
        y = torch.matmul(attn, v).transpose(1, 2).reshape(B, L, d)
        h = h + self.out(y)
        h = h + self.mlp2(F.gelu(self.mlp1(self.ln2(h))))
        return h


class CausalGPT(nn.Module):
    def __init__(self, vocab, ctx, d, heads, layers, ff):
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.zeros(1, ctx, d))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([Block(d, heads, ff) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=True)
        mask = torch.triu(torch.ones(ctx, ctx), diagonal=1) * -1e9
        self.register_buffer("mask", mask[None, None, :, :], persistent=False)

    def forward(self, idx):
        B, L = idx.shape
        h = self.tok(idx) + self.pos[:, :L, :]
        for blk in self.blocks:
            h = blk(h, self.mask)
        return self.head(self.ln_f(h))


def model_accounting(cfg):
    d, layers, ff = cfg["d"], cfg["layers"], cfg["ff"]
    L = CTX
    params = (VOCAB * d + L * d + layers * (4 * d * d + 2 * d * ff + 9 * d + ff)
              + 2 * d + d * VOCAB + VOCAB)
    mac = layers * (4 * L * d * d + 2 * L * L * d + 2 * L * d * ff) + L * d * VOCAB
    return params, mac


def manual_adamw_step(params, ms, vs, step_t, b1p, b2p, lr_t,
                      beta1=0.9, beta2=0.999, eps=1e-8, wd=0.01):
    step_t.add_(1.0)
    b1p.mul_(beta1)
    b2p.mul_(beta2)
    bc1 = 1.0 - b1p
    bc2 = 1.0 - b2p
    denom_bc2 = torch.sqrt(bc2)
    step_scale = lr_t / bc1
    wd_scale = 1.0 - wd * lr_t
    for p, m, v in zip(params, ms, vs):
        g = p.grad
        m.mul_(beta1).add_(g, alpha=1.0 - beta1)
        v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
        denom = v.sqrt() / denom_bc2 + eps
        p.mul_(wd_scale)
        p.sub_((m / denom) * step_scale)


def train_one(model_name, seed, device, updates, lr_hi, lr_lo, wd, ckpt_every,
              save_weights, weights_tag):
    d = get_data()
    cfg = CONFIGS[model_name]
    x_tr = d["train"]["x_ids"].astype(np.int64)
    y_tr = d["train"]["y_ids"].astype(np.int64)
    ntr = len(y_tr)
    torch.manual_seed(seed + 3000)
    net = CausalGPT(VOCAB, CTX, cfg["d"], cfg["heads"], cfg["layers"], cfg["ff"]).to(device)
    n_params, mac = model_accounting(cfg)
    actual_params = int(sum(p.numel() for p in net.parameters()))
    assert actual_params == n_params, (actual_params, n_params)
    params = [p for p in net.parameters() if p.requires_grad]
    ms = [torch.zeros_like(p) for p in params]
    vs = [torch.zeros_like(p) for p in params]
    step_t = torch.zeros((), device=device)
    b1p = torch.ones((), device=device)
    b2p = torch.ones((), device=device)
    lr_t = torch.zeros((), device=device)
    clip_t = torch.tensor(1.0, device=device)
    rng_b = np.random.default_rng(seed + 1)
    idxs = [rng_b.integers(0, ntr, BATCH) for _ in range(updates)]
    bx = torch.tensor(x_tr[np.stack(idxs)], dtype=torch.long)
    by = torch.tensor(y_tr[np.stack(idxs)], dtype=torch.long)
    sx = torch.zeros((BATCH, CTX), dtype=torch.long, device=device)
    sy = torch.zeros((BATCH,), dtype=torch.long, device=device)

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
        logits = net(sx)[:, -1, :]
        return F.cross_entropy(logits, sy)

    saved = copy.deepcopy(net.state_dict())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            zero_grads(); loss = loss_fn(); loss.backward(); clip_grads()
            with torch.no_grad():
                manual_adamw_step(params, ms, vs, step_t, b1p, b2p, lr_t, wd=wd)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    net.load_state_dict(saved)
    for m in ms:
        m.zero_()
    for v in vs:
        v.zero_()
    step_t.zero_(); b1p.fill_(1.0); b2p.fill_(1.0); zero_grads()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        zero_grads(); loss = loss_fn(); loss.backward(); clip_grads()
        with torch.no_grad():
            manual_adamw_step(params, ms, vs, step_t, b1p, b2p, lr_t, wd=wd)

    x_val = torch.tensor(d["val_eval"]["x_ids"].astype(np.int64), dtype=torch.long, device=device)
    y_val = torch.tensor(d["val_eval"]["y_ids"].astype(np.int64), dtype=torch.long, device=device)
    x_te = torch.tensor(d["test_eval"]["x_ids"].astype(np.int64), dtype=torch.long, device=device)
    y_te = torch.tensor(d["test_eval"]["y_ids"].astype(np.int64), dtype=torch.long, device=device)

    def eval_split(x, y):
        net.eval()
        losses, correct, n = 0.0, 0, 0
        with torch.no_grad():
            bs = 1024
            for i in range(0, len(y), bs):
                logits = net(x[i:i + bs])[:, -1, :]
                loss = F.cross_entropy(logits, y[i:i + bs], reduction="sum")
                losses += float(loss.item())
                correct += int((logits.argmax(dim=-1) == y[i:i + bs]).sum().item())
                n += len(y[i:i + bs])
        net.train()
        return losses / n, correct / n

    curve = []
    t0 = time.perf_counter()
    for step in range(updates):
        frac = step / max(1, updates - 1)
        lr = lr_lo + (lr_hi - lr_lo) * 0.5 * (1.0 + math.cos(math.pi * frac))
        sx.copy_(bx[step])
        sy.copy_(by[step])
        lr_t.fill_(float(lr))
        graph.replay()
        if (step + 1) % ckpt_every == 0 or step == 0:
            vce, vtok = eval_split(x_val, y_val)
            curve.append([step + 1, vtok, vce / math.log(2.0)])
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    vce, vtok = eval_split(x_val, y_val)
    tce, ttok = eval_split(x_te, y_te)
    if save_weights:
        wdir = HERE / "weights"
        wdir.mkdir(exist_ok=True)
        torch.save(net.state_dict(), wdir / f"{weights_tag}_{model_name}_s{seed}.pt")
    return {
        "model": model_name, "arc_width_match": cfg["arc_width"],
        "seed": seed, "updates": updates, "lr_hi": lr_hi, "lr_lo": lr_lo,
        "wd": wd, "batch": BATCH, "d_model": cfg["d"], "heads": cfg["heads"],
        "layers": cfg["layers"], "dim_ff": cfg["ff"], "params": actual_params,
        "mac_per_prediction": mac,
        "val_ce": vce, "val_token_acc": vtok, "val_bpc": vce / math.log(2.0),
        "test_ce": tce, "test_token_acc": ttok, "test_bpc": tce / math.log(2.0),
        "wall_seconds": wall,
    }, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(CONFIGS))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--updates", type=int, default=6000)
    ap.add_argument("--lr-hi", type=float, default=0.003)
    ap.add_argument("--lr-lo", type=float, default=0.0003)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--checkpoint-every", type=int, default=1000)
    ap.add_argument("--save-weights", action="store_true")
    ap.add_argument("--tag", default="tf_lang_v1")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    models = args.models.split(",")
    seeds = [int(x) for x in args.seeds.split(",")]
    rows, curves = [], []
    for name in models:
        for seed in seeds:
            row, curve = train_one(name, seed, device, args.updates, args.lr_hi,
                                   args.lr_lo, args.wd, args.checkpoint_every,
                                   args.save_weights, args.tag)
            rows.append(row)
            curves.append({"model": name, "seed": seed, "curve": curve})
            print(f"{name} s{seed}: val_tok={row['val_token_acc']:.4f} "
                  f"test_tok={row['test_token_acc']:.4f} test_bpc={row['test_bpc']:.4f} "
                  f"params={row['params']} mac={row['mac_per_prediction']} "
                  f"wall={row['wall_seconds']:.1f}s", flush=True)
    rows.sort(key=lambda r: (r["model"], r["seed"]))
    with open(HERE / f"arc_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for name in models:
        rs = [r for r in rows if r["model"] == name]
        c = {"n": len(rs), "params": rs[0]["params"],
             "mac_per_prediction": rs[0]["mac_per_prediction"],
             "arc_width_match": rs[0]["arc_width_match"]}
        for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc", "test_ce"):
            vals = [r[metric] for r in rs]
            c[f"{metric}_mean"] = float(np.mean(vals))
            c[f"{metric}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            c[f"{metric}_median"] = float(np.median(vals))
        summary[name] = c
    out = {
        "study": "arc_quasi_language_transformer_v1",
        "description": "Causal GPT-style Transformer baselines on 16-symbol TinyShakespeare context4 next-symbol task; matched configs for ARC widths64/128/256 plus 3.1x-budget strong reference; 3 seeds, 6000 AdamW+cosine updates.",
        "models": models, "seeds": seeds, "updates": args.updates,
        "lr_hi": args.lr_hi, "lr_lo": args.lr_lo, "wd": args.wd,
        "batch": BATCH, "context": CTX, "vocab": VOCAB, "summary": summary,
        "limits": "Derived Transformer baseline; compact GPT blocks, not literal TinyStories, GPU training wall not comparable to CPU ARC; synthetic 16-symbol quasi-language; 3 seeds.",
    }
    (HERE / f"arc_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (HERE / f"arc_{args.tag}_curves.json").write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
