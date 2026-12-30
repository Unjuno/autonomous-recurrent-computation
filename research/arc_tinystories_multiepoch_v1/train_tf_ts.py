"""GPT-style Transformer baseline for 64MiB TinyStories V2 train-prefix study.

Configs match ARC width256 budgets at horizon H (output bits + prep4).
Standard causal GPT has MAC/param ratio ~context length; to match ARC H with
context8 information we run length-H sequences with H-8 masked prefix pad
positions (keys masked, last position predicts next token), preserving real
context8 info while matching parameters and MAC.
Same TinyStories train windows/full-epoch batches (permutations from seed+1),
AdamW wd0.01+cosine, full epoch = all 20,480,000 windows once.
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
sys.path.insert(0, str(HERE))
from tinystories_data_train64 import CTX, VOCAB, full_epoch_batches, get_data  # noqa: E402

BATCH = 256
CONFIGS = {
    "TF_match_H12": {"d": 32, "heads": 8, "layers": 5, "ff": 128, "L": 12, "target": "ARC256_H12"},
    "TF_match_H8": {"d": 44, "heads": 4, "layers": 4, "ff": 88, "L": 8, "target": "ARC256_H8"},
    "TF_strong_H12": {"d": 56, "heads": 8, "layers": 6, "ff": 168, "L": 12, "target": "3x_ARC256_H12"},
    "TF_match_H19": {"d": 56, "heads": 8, "layers": 2, "ff": 160, "L": 19, "target": "ARC256_H19"},
    "TF_strong_H19": {"d": 92, "heads": 4, "layers": 2, "ff": 328, "L": 19, "target": "3x_ARC256_H19"},
    "TF_match_H16": {"d": 52, "heads": 2, "layers": 2, "ff": 192, "L": 16, "target": "ARC256_H16"},
    "TF_strong_H16": {"d": 94, "heads": 2, "layers": 2, "ff": 316, "L": 16, "target": "3x_ARC256_H16"},
    "TF_match_H21": {"d": 52, "heads": 2, "layers": 2, "ff": 188, "L": 21, "target": "ARC256_H21"},
    "TF_strong_H21": {"d": 90, "heads": 2, "layers": 2, "ff": 344, "L": 21, "target": "3x_ARC256_H21"},
    "TF_match_H27": {"d": 50, "heads": 2, "layers": 2, "ff": 200, "L": 27, "target": "ARC256_H27"},
    "TF_strong_H27": {"d": 88, "heads": 2, "layers": 2, "ff": 352, "L": 27, "target": "3x_ARC256_H27"},
    "TF_match_H19_w384": {"d": 78, "heads": 2, "layers": 2, "ff": 296, "L": 19, "target": "ARC384_H19"},
    "TF_match_H19_w768": {"d": 156, "heads": 4, "layers": 2, "ff": 612, "L": 19, "target": "ARC768_H19"},
    "TF_strong_H19_w768": {"d": 192, "heads": 2, "layers": 2, "ff": 748, "L": 19, "target": "1.5x_ARC768_H19"},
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
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hd) + mask
        attn = torch.softmax(scores, dim=-1)
        y = torch.matmul(attn, v).transpose(1, 2).reshape(B, L, d)
        h = h + self.out(y)
        h = h + self.mlp2(F.gelu(self.mlp1(self.ln2(h))))
        return h


class CausalGPT(nn.Module):
    def __init__(self, vocab, L, pad, d, heads, layers, ff):
        super().__init__()
        self.L, self.pad = L, pad
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.zeros(1, L, d))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([Block(d, heads, ff) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=True)
        mask = torch.triu(torch.ones(L, L), diagonal=1) * -1e9
        if pad > 0:
            mask[:, :pad] = -1e9
        self.register_buffer("mask", mask[None, None, :, :], persistent=False)

    def forward(self, idx):
        h = self.tok(idx) + self.pos
        for blk in self.blocks:
            h = blk(h, self.mask)
        return self.head(self.ln_f(h))


def model_accounting(cfg):
    d, layers, ff, L = cfg["d"], cfg["layers"], cfg["ff"], cfg["L"]
    params = (VOCAB * d + L * d + layers * (4 * d * d + 2 * d * ff + 9 * d + ff)
              + 2 * d + d * VOCAB + VOCAB)
    mac = layers * (4 * L * d * d + 2 * L * L * d + 2 * L * d * ff) + L * d * VOCAB
    return params, mac


def manual_adamw_step(params, ms, vs, step_t, b1p, b2p, lr_t, beta1=0.9, beta2=0.999,
                      eps=1e-8, wd=0.01):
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


def pad_batch(x_ids_np, L):
    pad = L - CTX
    if pad == 0:
        return x_ids_np.astype(np.int64)
    out = np.zeros((len(x_ids_np), L), dtype=np.int64)
    out[:, pad:] = x_ids_np
    return out


def train_one(name, seed, device, batch, max_updates, lr_hi, lr_lo, wd, save_weights, tag, bf16=False, epochs=1):
    d = get_data()
    cfg = CONFIGS[name]
    L, pad = cfg["L"], cfg["L"] - CTX
    raw_x = d["train"]["x_ids"]
    raw_y = d["train"]["y_ids"]
    ntr = len(raw_y)
    if epochs == 1:
        batches, updates = full_epoch_batches(seed, batch, max_updates if max_updates > 0 else None)
    else:
        if ntr % batch != 0:
            raise ValueError(f"batch {batch} does not divide {ntr}")
        updates = (ntr // batch) * epochs
        if max_updates > 0 and max_updates < updates:
            updates = max_updates
        use = np.concatenate([
            np.random.default_rng(seed + 1 + ep).permutation(ntr)
            for ep in range(epochs)
        ])
        batches = use[: updates * batch].reshape(updates, batch)
    idx_gpu = torch.tensor(batches, dtype=torch.long, device=device)
    tr_x_gpu = torch.tensor(raw_x, dtype=torch.int8, device=device)
    tr_y_gpu = torch.tensor(raw_y, dtype=torch.int8, device=device)
    torch.manual_seed(seed + 3000)
    net = CausalGPT(VOCAB, L, pad, cfg["d"], cfg["heads"], cfg["layers"], cfg["ff"]).to(device)
    n_params, mac = model_accounting(cfg)
    actual = int(sum(p.numel() for p in net.parameters()))
    assert actual == n_params, (actual, n_params)
    params = [p for p in net.parameters() if p.requires_grad]
    ms = [torch.zeros_like(p) for p in params]
    vs = [torch.zeros_like(p) for p in params]
    step_t = torch.zeros((), device=device)
    b1p = torch.ones((), device=device)
    b2p = torch.ones((), device=device)
    lr_t = torch.zeros((), device=device)
    clip_t = torch.tensor(1.0, device=device)
    sx = torch.zeros((batch, L), dtype=torch.long, device=device)
    sy = torch.zeros((batch,), dtype=torch.long, device=device)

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
        if bf16:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = net(sx)[:, -1, :]
                return F.cross_entropy(logits, sy)
        return F.cross_entropy(net(sx)[:, -1, :], sy)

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

    x_val = torch.tensor(pad_batch(d["val_eval"]["x_ids"], L), dtype=torch.long, device=device)
    y_val = torch.tensor(d["val_eval"]["y_ids"].astype(np.int64), dtype=torch.long, device=device)
    x_te = torch.tensor(pad_batch(d["test_eval"]["x_ids"], L), dtype=torch.long, device=device)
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
    ckpt_every = max(1, updates // 5)
    t0 = time.perf_counter()
    for step in range(updates):
        frac = step / max(1, updates - 1)
        lr = lr_lo + (lr_hi - lr_lo) * 0.5 * (1.0 + math.cos(math.pi * frac))
        idx = idx_gpu[step]
        if pad > 0:
            sx[:, pad:].copy_(tr_x_gpu[idx].long())
        else:
            sx.copy_(tr_x_gpu[idx].long())
        sy.copy_(tr_y_gpu[idx].long())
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
        torch.save({"state": net.state_dict(), "model": name, "L": L, "pad": pad},
                   wdir / f"{tag}_{name}_s{seed}.pt")
    return {
        "model": name, "target_budget": cfg["target"], "seed": seed,
        "batch": batch, "updates": updates, "epoch_windows": updates * batch,
        "full_epoch": bool(epochs == 1 and updates * batch == ntr), "epochs": epochs,
        "lr_hi": lr_hi, "lr_lo": lr_lo, "wd": wd, "bf16": bool(bf16),
        "L_padded": L, "pad_prefix": pad, "d_model": cfg["d"], "heads": cfg["heads"],
        "layers": cfg["layers"], "dim_ff": cfg["ff"], "params": actual,
        "mac_per_prediction": mac,
        "val_ce": vce, "val_token_acc": vtok, "val_bpc": vce / math.log(2.0),
        "test_ce": tce, "test_token_acc": ttok, "test_bpc": tce / math.log(2.0),
        "wall_seconds": wall,
    }, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(CONFIGS))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--max-updates", type=int, default=0)
    ap.add_argument("--lr-hi", type=float, default=0.003)
    ap.add_argument("--lr-lo", type=float, default=0.0003)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--save-weights", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--tag", default="ts_tf")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    models = args.models.split(",")
    seeds = [int(x) for x in args.seeds.split(",")]
    rows, curves = [], []
    for name in models:
        for seed in seeds:
            row, curve = train_one(name, seed, device, args.batch, args.max_updates,
                                   args.lr_hi, args.lr_lo, args.wd, args.save_weights, args.tag,
                                   bf16=args.bf16, epochs=args.epochs)
            rows.append(row)
            curves.append({"model": name, "seed": seed, "curve": curve})
            print(f"{name} s{seed}: tok={row['test_token_acc']:.4f} bpc={row['test_bpc']:.4f} "
                  f"params={row['params']} mac={row['mac_per_prediction']} "
                  f"updates={row['updates']} wall={row['wall_seconds']:.1f}s", flush=True)
    rows.sort(key=lambda r: (r["model"], r["seed"]))
    with open(HERE / f"arc_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for name in models:
        rs = [r for r in rows if r["model"] == name]
        c = {"n": len(rs), "params": rs[0]["params"],
             "mac_per_prediction": rs[0]["mac_per_prediction"],
             "target_budget": rs[0]["target_budget"],
             "L_padded": rs[0]["L_padded"], "batch": args.batch,
             "updates": rs[0]["updates"], "epoch_windows": rs[0]["epoch_windows"],
             "full_epoch": rs[0]["full_epoch"], "epochs": args.epochs}
        for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc", "test_ce"):
            vals = [r[metric] for r in rs]
            c[f"{metric}_mean"] = float(np.mean(vals))
            c[f"{metric}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            c[f"{metric}_median"] = float(np.median(vals))
        summary[name] = c
    out = {
        "study": "arc_tinystories_multiepoch_tf_v1",
        "description": f"GPT-style Transformer baselines on 64MiB TinyStories V2 train prefix full epoch (bf16 train, FP32 eval); models={models}, seeds={seeds}, batch={args.batch}, updates={rows[0]['updates']}, lr={args.lr_hi}->{args.lr_lo}, wd={args.wd}.",
        "models": models, "seeds": seeds, "batch": args.batch,
        "updates": rows[0]["updates"], "full_epoch": rows[0]["full_epoch"],
        "lr_hi": args.lr_hi, "lr_lo": args.lr_lo, "wd": args.wd,
        "context": CTX, "vocab": VOCAB, "summary": summary,
        "limits": "Derived GPT-style bf16 baseline; padded prefix positions for ARC horizon budget matching; reduced 16-symbol alphabet; not literal TinyStories/frontier checkpoint.",
    }
    (HERE / f"arc_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (HERE / f"arc_{args.tag}_curves.json").write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
