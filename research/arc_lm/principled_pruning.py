"""Principled pruning: causal net-contribution based pruning for step-loop LM.

Instead of magnitude pruning (|W[i,j]| < threshold), this script computes
the causal net contribution of each W element:
  net_contribution[i,j] = error(W without [i,j]) - error(W with [i,j])
Elements where |net_contribution| < threshold are pruned.

This implements the insight: "the coefficient is noise relative to the signal;
when noise cancels out (net contribution ~0), the path can be pruned."

Derived architecture (not Original ARC). Directional diagnostic.
"""
from __future__ import annotations
import argparse
import json
import math
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from arc_lm_v1 import batched, bpc, evaluate  # noqa: E402
from arc_step_lm_bytes_v1 import load_bytes  # noqa: E402
from arc_step_lm_v1 import ARCStepLM  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--inner", type=int, default=2)
    ap.add_argument("--sparsity", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.0001)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="enwik8_20m.txt")
    ap.add_argument("--out", type=str, default="principled_pruning.json")
    ap.add_argument("--save", type=str, default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / args.data)
    model = ARCStepLM(data["vocab"], width=args.width, inner_steps=args.inner, seed=args.seed).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    rng = torch.Generator().manual_seed(42)
    x, y = batched(data["test"], args.batch, args.seq, rng, device)

    # 1. Baseline loss
    with torch.no_grad():
        logits_base = model(x)
        loss_base = F.cross_entropy(logits_base.reshape(-1, logits_base.shape[-1]), y.reshape(-1))

    # 2. Causal net contribution for each W[i,j]
    # Use a subset of elements for efficiency (top-k by gradient magnitude first)
    model.zero_grad()
    logits = model(x)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
    loss.backward()
    grad_W = model.W.grad.detach().abs()

    # Select candidate elements: top 2x sparsity by gradient magnitude
    n_candidates = min(int(args.width * args.width * args.sparsity * 2), args.width * args.width)
    flat_grad = grad_W.flatten()
    _, candidate_idx = torch.topk(flat_grad, n_candidates)

    # Compute net contribution for candidates
    net_contrib = torch.zeros(args.width * args.width, device=device)
    for idx in candidate_idx:
        i, j = divmod(idx.item(), args.width)
        original = model.W.data[i, j].clone()
        model.W.data[i, j] = 0.0
        with torch.no_grad():
            logits_p = model(x)
            loss_p = F.cross_entropy(logits_p.reshape(-1, logits_p.shape[-1]), y.reshape(-1))
        net_contrib[idx] = (loss_p - loss_base).item()
        model.W.data[i, j] = original

    # 3. Prune: elements where |net_contribution| < threshold
    abs_contrib = net_contrib.abs()
    # Only consider candidates; non-candidates get 0 contribution (not pruned)
    abs_contrib[abs_contrib == 0] = float("inf")  # protect non-candidates
    # Recompute threshold on candidates only
    candidate_contrib = abs_contrib[candidate_idx]
    k = int(len(candidate_idx) * args.sparsity)
    if k > 0:
        threshold = torch.kthvalue(candidate_contrib, k).values
    else:
        threshold = 0.0
    mask = (abs_contrib >= threshold).float()
    # Non-candidates always kept
    mask[~torch.isin(torch.arange(mask.numel(), device=device), candidate_idx)] = 1.0

    # 4. Apply mask
    with torch.no_grad():
        model.W.data.mul_(mask.view(args.width, args.width))

    # 5. Causal verification
    with torch.no_grad():
        logits_pruned = model(x)
        loss_pruned = F.cross_entropy(logits_pruned.reshape(-1, logits_pruned.shape[-1]), y.reshape(-1))

    # Random mask control
    rand_mask = torch.ones_like(model.W)
    rand_idx = torch.randperm(args.width * args.width, device=device)[:int(args.width * args.width * args.sparsity)]
    rand_mask.flatten()[rand_idx] = 0.0
    original_W = model.W.data.clone()
    model.W.data.mul_(rand_mask)
    with torch.no_grad():
        logits_rand = model(x)
        loss_rand = F.cross_entropy(logits_rand.reshape(-1, logits_rand.shape[-1]), y.reshape(-1))
    model.W.data.copy_(original_W)

    # 6. Fine-tune with gradient masking
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = torch.Generator().manual_seed(args.seed + 1)
    t0 = time.time()
    for step in range(args.steps):
        xb, yb = batched(data["train"], args.batch, args.seq, rng, device)
        logits = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
        opt.zero_grad()
        loss.backward()
        if model.W.grad is not None:
            model.W.grad.mul_(mask.view(args.width, args.width))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            model.W.data.mul_(mask.view(args.width, args.width))
        if (step + 1) % 500 == 0 or step == 0:
            print(f"principled prune sp={args.sparsity} step {step + 1}/{args.steps} ce {float(loss):.4f}", flush=True)

    va = evaluate(model, data["val"], args.batch, args.seq, device)
    te = evaluate(model, data["test"], args.batch, args.seq, device)

    nonzero = int(mask.sum().item())
    total = mask.numel()
    rec = {
        "study": "principled_pruning",
        "tag": f"principled_prune_w{args.width}_sp{args.sparsity}",
        "width": args.width, "inner": args.inner, "sparsity": args.sparsity,
        "params": model.params(), "nonzero_W": nonzero, "total_W": total,
        "actual_sparsity_W": 1 - nonzero / total,
        "steps": args.steps, "lr": args.lr, "seed": args.seed,
        "baseline_loss": float(loss_base), "pruned_loss": float(loss_pruned),
        "random_pruned_loss": float(loss_rand),
        "loss_increase_pruned": float(loss_pruned - loss_base),
        "loss_increase_random": float(loss_rand - loss_base),
        "pruned_vs_random_ratio": float((loss_pruned - loss_base) / (loss_rand - loss_base)) if (loss_rand - loss_base) > 0 else float("inf"),
        "val_bpc": bpc(va), "test_bpc": bpc(te), "wall_seconds": time.time() - t0,
        "device": str(device),
        "importance_stats": {
            "mean": float(net_contrib[net_contrib != 0].mean()) if (net_contrib != 0).any() else 0.0,
            "max": float(net_contrib.max()),
            "min": float(net_contrib.min()),
            "n_candidates": n_candidates,
            "n_pruned": int((mask == 0).sum().item()),
        },
        "limits": "Derived architecture; causal net-contribution pruning on W only; fine-tune with CE; single seed; not Original ARC.",
    }

    out_path = HERE / "results" / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    if args.save:
        torch.save(model.state_dict(), args.save)
        print(f"saved pruned checkpoint to {args.save}", flush=True)
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()
PY