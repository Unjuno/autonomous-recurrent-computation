"""Mechanism discovery on char-level ARCLM models (simplified, no feedback).

ARCLM architecture: h <- GELU(h @ W.T) with token injection h <- h + emb(token).
No feedback bit, no inner steps. W is width×width.

Tests whether causal attribution can identify shared computation circuits.
Derived architecture (not Original ARC). Directional diagnostic only.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "adaptive_self_organization" / "src"))

import arc_lm_v1  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--vocab", type=int, default=65)
    ap.add_argument("--seq", type=int, default=32)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--data", default="tinyshakespeare.txt")
    ap.add_argument("--out", type=str, default="mechanism_discovery_arclm.json")
    args = ap.parse_args()

    device = torch.device("cpu")  # CPU for mechanism discovery
    torch.set_num_threads(4)

    # Load data
    data_path = HERE / "data" / args.data
    text = data_path.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    ids = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)

    # Load model
    model = arc_lm_v1.ARCLM(args.vocab, width=args.width, k_steps=1, seed=0).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt)
    model.eval()

    # Use a fixed batch of test data
    rng = torch.Generator().manual_seed(42)
    ix = torch.randint(len(ids) - args.seq - 1, (args.batch,), generator=rng)
    x = torch.stack([ids[i : i + args.seq] for i in ix]).to(device)
    y = torch.stack([ids[i + 1 : i + args.seq + 1] for i in ix]).to(device)

    # 1. Gradient attribution
    model.zero_grad()
    logits = model(x)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
    loss.backward()
    grad_W = model.W.grad.detach().abs()

    # 2. Top-k important elements per token
    top_elements_per_token = []
    for t in range(min(args.seq, 8)):
        model.zero_grad()
        logits_t = model(x)[:, t, :]
        target_t = y[:, t]
        loss_t = F.cross_entropy(logits_t, target_t)
        loss_t.backward(retain_graph=True)
        g = model.W.grad.detach().abs()
        flat = g.flatten()
        k = min(args.top_k, flat.numel())
        vals, idx = torch.topk(flat, k)
        coords = [(int(i // args.width), int(i % args.width)) for i in idx.tolist()]
        top_elements_per_token.append(coords)

    # 3. Overlap between tokens
    overlaps = []
    for i in range(len(top_elements_per_token)):
        for j in range(i + 1, len(top_elements_per_token)):
            set_i = set(top_elements_per_token[i])
            set_j = set(top_elements_per_token[j])
            inter = len(set_i & set_j)
            union = len(set_i | set_j)
            overlaps.append({"token_i": i, "token_j": j, "intersection": inter,
                            "jaccard": inter / union if union else 0.0})

    # 4. Causal verification: zero top-k elements and measure error increase
    global_grad = grad_W.flatten()
    k_global = min(args.top_k, global_grad.numel())
    _, top_idx_global = torch.topk(global_grad, k_global)
    mask = torch.ones_like(model.W)
    mask.flatten()[top_idx_global] = 0.0

    with torch.no_grad():
        logits_base = model(x)
        loss_base = F.cross_entropy(logits_base.reshape(-1, logits_base.shape[-1]), y.reshape(-1))

    original_W = model.W.data.clone()
    model.W.data.mul_(mask)
    with torch.no_grad():
        logits_pruned = model(x)
        loss_pruned = F.cross_entropy(logits_pruned.reshape(-1, logits_pruned.shape[-1]), y.reshape(-1))
    model.W.data.copy_(original_W)

    # Random mask control
    rand_mask = torch.ones_like(model.W)
    rand_idx = torch.randperm(args.width * args.width)[:k_global]
    rand_mask.flatten()[rand_idx] = 0.0
    model.W.data.mul_(rand_mask)
    with torch.no_grad():
        logits_rand = model(x)
        loss_rand = F.cross_entropy(logits_rand.reshape(-1, logits_rand.shape[-1]), y.reshape(-1))
    model.W.data.copy_(original_W)

    # 5. Per-element importance distribution
    grad_flat = grad_W.flatten()
    importance_stats = {
        "mean": float(grad_flat.mean()),
        "std": float(grad_flat.std()),
        "max": float(grad_flat.max()),
        "min": float(grad_flat.min()),
        "median": float(grad_flat.median()),
        "top1pct_threshold": float(torch.quantile(grad_flat, 0.99)),
        "fraction_above_median": float((grad_flat > grad_flat.median()).float().mean()),
    }

    result = {
        "study": "mechanism_discovery_arclm",
        "model": args.ckpt,
        "width": args.width,
        "vocab": args.vocab,
        "seq_len": args.seq,
        "top_k": args.top_k,
        "batch": args.batch,
        "baseline_loss": float(loss_base),
        "pruned_loss": float(loss_pruned),
        "random_pruned_loss": float(loss_rand),
        "loss_increase_pruned": float(loss_pruned - loss_base),
        "loss_increase_random": float(loss_rand - loss_base),
        "pruned_vs_random_ratio": float((loss_pruned - loss_base) / (loss_rand - loss_base)) if (loss_rand - loss_base) > 0 else float("inf"),
        "mean_overlap_intersection": float(sum(o["intersection"] for o in overlaps) / len(overlaps)) if overlaps else 0.0,
        "mean_overlap_jaccard": float(sum(o["jaccard"] for o in overlaps) / len(overlaps)) if overlaps else 0.0,
        "importance_stats": importance_stats,
        "limits": "Gradient attribution + causal verification on fixed test batch; ARCLM architecture (no feedback); single model; directional diagnostic only.",
    }

    out_path = HERE / "results" / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
PY