"""Parameter-space optimizer experiments on the byte-level step-LM (derived).

Tests two optimization ideas that act directly on the parameter matrix:
  1. Muon: orthogonalized-momentum updates for the dense W (Newton-Schulz),
     Adam for embedding/head.
  2. Periodic orthogonal projection (polar factor via SVD) of W every k steps.

Architecture is the dense step-LM (ArchStepLM) so the optimizer effect is isolated.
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
from arc_step_lm_bytes_arch_v1 import ArchStepLM  # noqa: E402

RESULTS = HERE / "results"


def zeropower_via_newtonschulz5(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    X = X / (X.norm() + 1e-7)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


def polar_orthogonal(W):
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    return U @ Vh


def train_opt(data, steps, device, width=512, inner=2, lr=0.0005, lr_min=0.00005,
              batch=16, seq=64, seed=0, optimizer="adam", muon_lr=0.01, momentum=0.95,
              orth_every=0, norm="none", norm_place="z", activation="gelu",
              feedback=1.0, clip=1.0, verbose=False):
    torch.manual_seed(seed)
    model = ArchStepLM(data["vocab"], width=width, inner_steps=inner, seed=seed,
                       feedback=feedback, activation=activation, param="dense",
                       norm=norm, norm_place=norm_place).to(device)
    rng = torch.Generator().manual_seed(seed + 1)
    if optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        buf = None
    elif optimizer == "muon":
        non_w = [p for n, p in model.named_parameters() if n != "W"]
        opt = torch.optim.Adam(non_w, lr=lr)
        buf = torch.zeros_like(model.W)
    else:
        raise ValueError(optimizer)
    for step in range(steps):
        frac = step / max(1, steps - 1)
        cur_lr = lr_min + (lr - lr_min) * 0.5 * (1 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = cur_lr
        x, y = batched(data["train"], batch, seq, rng, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        if clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        if optimizer == "muon":
            cur_mu = muon_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
            with torch.no_grad():
                buf.mul_(momentum).add_(model.W.grad)
                upd = zeropower_via_newtonschulz5(buf)
                upd = upd * max(1.0, model.W.size(0) / model.W.size(1)) ** 0.5
                model.W.add_(upd, alpha=-cur_mu)
            opt.step()
            model.W.grad = None
        else:
            opt.step()
        if orth_every and (step + 1) % orth_every == 0:
            with torch.no_grad():
                model.W.copy_(polar_orthogonal(model.W))
        if verbose and ((step + 1) % 500 == 0 or step == 0):
            print(f"opt={optimizer} mu={muon_lr} orth={orth_every} step {step + 1}/{steps} ce {float(loss):.4f}", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--inner", type=int, default=2)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.0005)
    ap.add_argument("--lr-min", type=float, default=0.00005)
    ap.add_argument("--optimizer", default="adam")
    ap.add_argument("--muon-lr", type=float, default=0.01)
    ap.add_argument("--momentum", type=float, default=0.95)
    ap.add_argument("--orth-every", type=int, default=0)
    ap.add_argument("--norm", default="none")
    ap.add_argument("--activation", default="gelu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    t0 = time.time()
    model = train_opt(data, args.steps, device, width=args.width, inner=args.inner,
                      lr=args.lr, lr_min=args.lr_min, batch=args.batch, seq=args.seq,
                      seed=args.seed, optimizer=args.optimizer, muon_lr=args.muon_lr,
                      momentum=args.momentum, orth_every=args.orth_every, norm=args.norm,
                      activation=args.activation)
    va = evaluate(model, data["val"], args.batch, args.seq, device)
    te = evaluate(model, data["test"], args.batch, args.seq, device)
    tag = args.tag or f"opt_{args.optimizer}_mu{args.muon_lr}_orth{args.orth_every}_{args.steps}"
    rec = {"study": "opt_experiments_v1", "tag": tag, "width": args.width, "inner": args.inner,
           "steps": args.steps, "seq": args.seq, "batch": args.batch, "lr": args.lr,
           "lr_min": args.lr_min, "optimizer": args.optimizer, "muon_lr": args.muon_lr,
           "momentum": args.momentum, "orth_every": args.orth_every, "norm": args.norm,
           "activation": args.activation, "seed": args.seed, "params": model.params(),
           "val_bpc": bpc(va), "test_bpc": bpc(te), "wall_seconds": time.time() - t0,
           "device": str(device),
           "limits": "Derived architecture (step-LM); optimizer experiment; single seed; short-horizon relative comparison."}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()