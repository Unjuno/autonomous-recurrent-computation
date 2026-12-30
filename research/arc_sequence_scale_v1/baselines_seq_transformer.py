"""Compact Transformer encoder-decoder baseline for arc_sequence_scale_v1.

Parallel-query decoder (all L output positions emitted at once, no causal
mask) over the same one-shot input token sequences and splits as
sequence_scale_pilot.py. Two scale-matched configs:
  scale 56:  d=12, 1 enc + 1 dec layer, 4 heads, ff=24 (~3.5k params)
  scale 112: d=24, 1 enc + 1 dec layer, 4 heads, ff=48 (~13k params)
Trained with the same Adam lr1e-3, clip1, 2000 updates, batch32 as ARC;
batch index streams identical. Cross-entropy on the L output tokens.
CUDA-graph replay trainer makes the 36-run sweep practical.
PyTorch GPU baseline; derived benchmark pilot, not frontier-scale.
"""
from __future__ import annotations
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sequence_scale_pilot import (  # noqa: E402
    K, TRAIN, VAL, TEST, BATCH, LR, apply_task, build_data,
)

UPDATES = 2000


class SeqTransformer(nn.Module):
    def __init__(self, length, d_model, nhead, num_layers, dim_ff):
        super().__init__()
        self.length = length
        self.tok = nn.Embedding(K, d_model)
        self.pos = nn.Parameter(torch.zeros(1, length, d_model))
        self.queries = nn.Parameter(torch.zeros(1, length, d_model))
        nn.init.normal_(self.pos, std=0.02)
        nn.init.normal_(self.queries, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=0.0, activation="gelu", batch_first=True)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=0.0, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, K)

    def forward(self, idx):
        B = idx.shape[0]
        mem = self.encoder(self.tok(idx) + self.pos)
        q = self.queries.expand(B, -1, -1)
        dec = self.decoder(q, mem)
        return self.head(dec)


def make_model(scale, length):
    if scale == 56:
        d, heads, layers, ff = 12, 4, 1, 24
    elif scale == 112:
        d, heads, layers, ff = 24, 4, 1, 48
    else:
        raise ValueError(scale)
    model = SeqTransformer(length, d, heads, layers, ff)
    n_params = int(sum(p.numel() for p in model.parameters()))
    per_enc = 4 * length * d * d + 2 * length * length * d + 2 * length * d * ff
    per_dec = 8 * length * d * d + 4 * length * length * d + 2 * length * d * ff
    mac = layers * (per_enc + per_dec) + length * d * K
    return model, d, heads, layers, ff, n_params, mac


def manual_adam_step(params, ms, vs, step_t, b1p, b2p, lr_t,
                     beta1=0.9, beta2=0.999, eps=1e-8):
    step_t.add_(1.0)
    b1p.mul_(beta1)
    b2p.mul_(beta2)
    bc1 = 1.0 - b1p
    bc2 = 1.0 - b2p
    denom_bc2 = torch.sqrt(bc2)
    step_scale = lr_t / bc1
    for p, m, v in zip(params, ms, vs):
        g = p.grad
        m.mul_(beta1).add_(g, alpha=1.0 - beta1)
        v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
        denom = v.sqrt() / denom_bc2 + eps
        p.sub_((m / denom) * step_scale)


def train_one(scale, task, length, seed, device, updates, ckpt_every):
    data = build_data(length, 7100 + length)
    x_tr = data["train"]
    y_tr = apply_task(x_tr, task)
    x_val = data["val"]
    y_val = apply_task(x_val, task)
    x_te = data["test"]
    y_te = apply_task(x_te, task)
    torch.manual_seed(seed + 7000 + scale)
    net, d, heads, layers, ff, n_params, mac = make_model(scale, length)
    net = net.to(device)
    xval = torch.tensor(x_val, dtype=torch.long, device=device)
    xte = torch.tensor(x_te, dtype=torch.long, device=device)
    rng_b = np.random.default_rng(seed + 2000)
    batch_idx = [rng_b.integers(0, TRAIN, BATCH) for _ in range(updates)]

    def eval_pred(x, y):
        net.eval()
        with torch.no_grad():
            logits = net(x)
            loss = float(F.cross_entropy(
                logits.reshape(-1, K),
                torch.tensor(y.reshape(-1), dtype=torch.long, device=device)).item())
            pred = logits.argmax(dim=-1).cpu().numpy()
        net.train()
        tok = float(np.mean(pred == y))
        exact = float(np.mean(np.all(pred == y, axis=1)))
        return loss, tok, exact

    curve = []
    gate_099, gate_100 = None, None
    t0 = time.perf_counter()

    if device.type == "cuda" and updates >= 4:
        # Precompute all mini-batches on CPU, then copy per graph replay.
        bx = torch.tensor(x_tr[np.stack(batch_idx)], dtype=torch.long)
        by = torch.tensor(y_tr[np.stack(batch_idx)], dtype=torch.long)
        sx = torch.zeros((BATCH, length), dtype=torch.long, device=device)
        sy = torch.zeros((BATCH, length), dtype=torch.long, device=device)
        params = [p for p in net.parameters() if p.requires_grad]
        ms = [torch.zeros_like(p) for p in params]
        vs = [torch.zeros_like(p) for p in params]
        step_t = torch.zeros((), device=device)
        b1p = torch.ones((), device=device)
        b2p = torch.ones((), device=device)
        lr_t = torch.tensor(float(LR), device=device)
        clip_t = torch.tensor(1.0, device=device)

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

        saved = copy.deepcopy(net.state_dict())
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                zero_grads()
                logits = net(sx)
                loss = F.cross_entropy(logits.reshape(-1, K), sy.reshape(-1))
                loss.backward()
                clip_grads()
                with torch.no_grad():
                    manual_adam_step(params, ms, vs, step_t, b1p, b2p, lr_t)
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
            zero_grads()
            logits = net(sx)
            loss = F.cross_entropy(logits.reshape(-1, K), sy.reshape(-1))
            loss.backward()
            clip_grads()
            with torch.no_grad():
                manual_adam_step(params, ms, vs, step_t, b1p, b2p, lr_t)
        for step in range(updates):
            sx.copy_(bx[step])
            sy.copy_(by[step])
            graph.replay()
            if (step + 1) % ckpt_every == 0 or step == 0:
                _, vtok, vexact = eval_pred(xval, y_val)
                curve.append([step + 1, vtok, vexact])
                if gate_099 is None and vexact >= 0.99:
                    gate_099 = step + 1
                if gate_100 is None and vexact >= 1.0:
                    gate_100 = step + 1
        torch.cuda.synchronize()
    else:
        # Eager fallback (CPU / tiny smoke runs).
        opt = torch.optim.Adam(net.parameters(), lr=LR)
        xtr = torch.tensor(x_tr, dtype=torch.long, device=device)
        ytr = torch.tensor(y_tr, dtype=torch.long, device=device)
        for step in range(updates):
            idx = torch.tensor(batch_idx[step], dtype=torch.long, device=device)
            opt.zero_grad()
            logits = net(xtr[idx])
            loss = F.cross_entropy(logits.reshape(-1, K), ytr[idx].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if (step + 1) % ckpt_every == 0 or step == 0:
                _, vtok, vexact = eval_pred(xval, y_val)
                curve.append([step + 1, vtok, vexact])
                if gate_099 is None and vexact >= 0.99:
                    gate_099 = step + 1
                if gate_100 is None and vexact >= 1.0:
                    gate_100 = step + 1
    wall = time.perf_counter() - t0
    vloss, vtok, vexact = eval_pred(xval, y_val)
    tloss, ttok, texact = eval_pred(xte, y_te)
    return {
        "model": f"TF{scale}", "scale": scale, "d_model": d, "heads": heads,
        "layers_each": layers, "dim_ff": ff, "task": task, "length": length,
        "seed": seed, "updates": updates, "lr": LR, "batch": BATCH,
        "params": n_params, "mac_per_example": mac,
        "val_ce": vloss, "val_token_acc": vtok, "val_exact_acc": vexact,
        "test_ce": tloss, "test_token_acc": ttok, "test_exact_acc": texact,
        "first_val_exact_ge099": gate_099, "first_val_exact_eq100": gate_100,
        "pass_val_exact_099": bool(vexact >= 0.99),
        "pass_test_exact_099": bool(texact >= 0.99),
        "pass_test_exact_100": bool(texact == 1.0),
        "wall_seconds": wall,
    }, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", default="56,112")
    ap.add_argument("--tasks", default="copy,reverse,swap_pairs")
    ap.add_argument("--lengths", default="6,10")
    ap.add_argument("--seeds", default="201,202,203")
    ap.add_argument("--updates", type=int, default=UPDATES)
    ap.add_argument("--checkpoint-every", type=int, default=250)
    ap.add_argument("--tag", default="seq_tf_v1")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    try:
        torch.backends.mha.set_fastpath_enabled(False)
    except Exception:
        pass
    scales = [int(x) for x in args.scales.split(",")]
    tasks = args.tasks.split(",")
    lengths = [int(x) for x in args.lengths.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    rows, curves = [], []
    for scale in scales:
        for task in tasks:
            for length in lengths:
                for seed in seeds:
                    row, curve = train_one(scale, task, length, seed, device,
                                           args.updates, args.checkpoint_every)
                    rows.append(row)
                    curves.append({"model": row["model"], "task": task, "length": length,
                                   "seed": seed, "curve": curve})
                    print(f"{row['model']} {task} L{length} s{seed}: "
                          f"val_exact={row['val_exact_acc']:.3f} test_exact={row['test_exact_acc']:.3f} "
                          f"test_tok={row['test_token_acc']:.3f} test_ce={row['test_ce']:.4g} "
                          f"params={row['params']} mac={row['mac_per_example']} "
                          f"wall={row['wall_seconds']:.1f}s", flush=True)
    rows.sort(key=lambda r: (r["scale"], r["task"], r["length"], r["seed"]))
    with open(HERE / f"arc_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for scale in scales:
        summary[str(scale)] = {}
        for task in tasks:
            summary[str(scale)][task] = {}
            for length in lengths:
                rs = [r for r in rows if r["scale"] == scale and r["task"] == task
                      and r["length"] == length]
                gates = [r["first_val_exact_ge099"] for r in rs
                         if r["first_val_exact_ge099"] is not None]
                summary[str(scale)][task][str(length)] = {
                    "n": len(rs), "params": rs[0]["params"],
                    "mac_per_example": rs[0]["mac_per_example"],
                    "pass_val_exact_099": sum(r["pass_val_exact_099"] for r in rs),
                    "pass_test_exact_099": sum(r["pass_test_exact_099"] for r in rs),
                    "pass_test_exact_100": sum(r["pass_test_exact_100"] for r in rs),
                    "median_val_exact_acc": float(np.median([r["val_exact_acc"] for r in rs])),
                    "median_test_exact_acc": float(np.median([r["test_exact_acc"] for r in rs])),
                    "min_test_exact_acc": float(np.min([r["test_exact_acc"] for r in rs])),
                    "max_test_exact_acc": float(np.max([r["test_exact_acc"] for r in rs])),
                    "median_test_token_acc": float(np.median([r["test_token_acc"] for r in rs])),
                    "median_test_ce": float(np.median([r["test_ce"] for r in rs])),
                    "gate_val_099_median": float(np.median(gates)) if gates else None,
                    "median_wall_seconds": float(np.median([r["wall_seconds"] for r in rs])),
                }
    out = {
        "study": "arc_sequence_scale_transformer_baseline_v1",
        "description": "Compact Transformer encoder-decoder baseline on arc_sequence_scale_v1 tasks/splits/updates.",
        "scales": scales, "tasks": tasks, "lengths": lengths, "seeds": seeds,
        "updates": args.updates, "summary": summary,
        "limits": "Compact 1-layer Transformer baselines (not frontier-scale), GPU PyTorch vs CPU ARC (wall not compared), synthetic 6-symbol sequence permutation tasks; derived benchmark pilot only.",
    }
    (HERE / f"arc_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (HERE / f"arc_{args.tag}_curves.json").write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
