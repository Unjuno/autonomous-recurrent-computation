"""Mechanism discovery: causal attribution on trained step-loop LM W matrix.

Phase 1 of Train-Then-Compress. Uses gradient-based attribution as a cheap proxy
to identify important W elements, then causal intervention (zeroing) to verify.

For each output position, computes:
1. Gradient attribution: |∂loss/∂W[i,j]| for all i,j
2. Top-k important elements per output
3. Overlap between outputs (mechanism sharing indicator)
4. Causal verification: zero top-k elements and measure error increase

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
from arc_lm_v1 import batched  # noqa: E402
from arc_step_lm_bytes_v1 import load_bytes  # noqa: E402
from arc_step_lm_v1 import ARCStepLM, RESULTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--inner", type=int, default=2)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--data", default="enwik8_20m.txt")
    ap.add_argument("--out", type=str, default="mechanism_discovery.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / args.data)
    model = ARCStepLM(data["vocab"], width=args.width, inner_steps=args.inner, seed=0).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    # Use a fixed batch of test data
    rng = torch.Generator().manual_seed(42)
    x, y = batched(data["test"], args.batch, args.seq, rng, device)

    # 1. Gradient attribution
    model.zero_grad()
    logits = model(x)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
    loss.backward()
    grad_W = model.W.grad.detach().abs()  # (width, width)

    # Per-output attribution: gradient of loss w.r.t. W, averaged
    # For causal verification, compute per-token gradient
    per_token_grads = []
    for t in range(min(args.seq, 8)):
        model.zero_grad()
        logits_t = model(x)[:, t, :]  # (batch, vocab)
        target_t = y[:, t]  # (batch,)
        loss_t = F.cross_entropy(logits_t, target_t)
        loss_t.backward(retain_graph=True)
        per_token_grads.append(model.W.grad.detach().abs().clone())

    # 2. Top-k important elements per token
    top_elements_per_token = []
    for g in per_token_grads:
        flat = g.flatten()
        k = min(args.top_k, flat.numel())
        vals, idx = torch.topk(flat, k)
        coords = [(int(i // args.width), int(i % args.width)) for i in idx.tolist()]
        top_elements_per_token.append(coords)

    # 3. Overlap between tokens (mechanism sharing)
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
    # Use global top-k
    global_grad = grad_W.flatten()
    k_global = min(args.top_k, global_grad.numel())
    _, top_idx_global = torch.topk(global_grad, k_global)
    mask = torch.ones_like(model.W)
    mask.flatten()[top_idx_global] = 0.0

    with torch.no_grad():
        logits_base = model(x)
        loss_base = F.cross_entropy(logits_base.reshape(-1, logits_base.shape[-1]), y.reshape(-1))

    # Apply mask
    original_W = model.W.data.clone()
    model.W.data.mul_(mask)
    with torch.no_grad():
        logits_pruned = model(x)
        loss_pruned = F.cross_entropy(logits_pruned.reshape(-1, logits_pruned.shape[-1]), y.reshape(-1))
    model.W.data.copy_(original_W)

    # Random mask control
    rand_mask = torch.ones_like(model.W)
    rand_idx = torch.randperm(global_grad.numel())[:k_global]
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
        "study": "mechanism_discovery",
        "model": args.ckpt,
        "width": args.width,
        "inner": args.inner,
        "top_k": args.top_k,
        "batch": args.batch,
        "seq_len": args.seq,
        "baseline_loss": float(loss_base),
        "pruned_loss": float(loss_pruned),
        "random_pruned_loss": float(loss_rand),
        "loss_increase_pruned": float(loss_pruned - loss_base),
        "loss_increase_random": float(loss_rand - loss_base),
        "pruned_vs_random_ratio": float((loss_pruned - loss_base) / (loss_rand - loss_base)) if (loss_rand - loss_base) > 0 else float("inf"),
        "top_elements_per_token": [[list(c) for c in tok] for tok in top_elements_per_token],
        "overlap_between_tokens": overlaps,
        "mean_overlap_intersection": float(sum(o["intersection"] for o in overlaps) / len(overlaps)) if overlaps else 0.0,
        "mean_overlap_jaccard": float(sum(o["jaccard"] for o in overlaps) / len(overlaps)) if overlaps else 0.0,
        "importance_stats": importance_stats,
        "limits": "Gradient attribution + causal verification on fixed test batch; single model; derived architecture; directional diagnostic only.",
    }

    out_path = HERE / "results" / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
PY