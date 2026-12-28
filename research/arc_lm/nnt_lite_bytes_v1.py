"""NNT-lite byte-level LM (derived architecture; NOT Original ARC).

Inspired by Neural Network of Transformers (NNT): N cells with independent
recurrent states h_j in R^d, a shared nonlinear block F, and learnable
communication operators between cells:

    u_j = sum_i M_ji h_i,   M_ji = a_ji I_d + U_ji V_ji   (low-rank correction)
    h_j <- F(u_j)

with external token injection h_j += emb(token)_j.  Topologies (full, local,
hub, self-only) mask which communication edges exist.

This is a derived architecture: it has multiple states and learnable
communication, so it is NOT the frozen single-dense-W ARC core.  It is
tested as an alternative direction alongside the step-LM.
"""
from __future__ import annotations
import argparse
import json
import math
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from arc_lm_v1 import batched, bpc, evaluate  # noqa: E402
from arc_step_lm_bytes_v1 import load_bytes  # noqa: E402

RESULTS = HERE / "results"


def activation_fn(name: str):
    name = name.lower()
    if name == "gelu":
        return F.gelu
    if name == "relu2":
        return lambda x: F.relu(x) ** 2
    if name == "swish":
        return F.silu
    if name == "tanh":
        return torch.tanh
    raise ValueError(f"unknown activation {name}")


def topology_mask(n: int, topology: str) -> torch.Tensor:
    """Return (n, n) mask where mask[j, i] = 1 if edge i -> j exists."""
    mask = torch.zeros(n, n)
    if topology == "full":
        mask.fill_(1.0)
    elif topology == "self":
        mask.fill_diagonal_(1.0)
    elif topology == "local":
        for j in range(n):
            mask[j, j] = 1.0
            mask[j, (j - 1) % n] = 1.0
            mask[j, (j + 1) % n] = 1.0
    elif topology == "hub":
        mask.fill_diagonal_(1.0)
        mask[0, :] = 1.0
        mask[:, 0] = 1.0
    elif topology == "ring":
        for j in range(n):
            mask[j, j] = 1.0
            mask[j, (j - 1) % n] = 1.0
    else:
        raise ValueError(f"unknown topology {topology}")
    return mask


class NNTLiteLM(nn.Module):
    def __init__(self, vocab: int, n_cells: int = 4, d: int = 128, inner_steps: int = 4,
                 rank: int = 1, topology: str = "full", seed: int = 0,
                 activation: str = "gelu"):
        super().__init__()
        self.vocab = vocab
        self.N = int(n_cells)
        self.d = int(d)
        self.inner = int(inner_steps)
        self.rank = int(rank)
        self.topology = topology
        self.D = self.N * self.d
        self.act = activation_fn(activation)

        g = torch.Generator().manual_seed(int(seed))
        self.emb = nn.Embedding(vocab, self.D)
        q, _ = torch.linalg.qr(torch.randn(self.d, self.d, generator=g))
        self.W = nn.Parameter(q)
        mask = topology_mask(self.N, topology)
        self.register_buffer("mask", mask)
        # a_ji starts as identity on diagonal, 0 off-diagonal (masked)
        a0 = torch.eye(self.N)
        self.a = nn.Parameter(a0)
        # low-rank correction terms, small init
        self.U = nn.Parameter(torch.randn(self.N, self.N, self.rank, self.d, generator=g) * 0.01)
        self.V = nn.Parameter(torch.randn(self.N, self.N, self.rank, self.d, generator=g) * 0.01)
        self.head = nn.Linear(self.D, vocab)

    def forward(self, tokens):
        b, t = tokens.shape
        dev = tokens.device
        h = torch.zeros(b, self.N, self.d, device=dev)
        logits = []
        for step_tok in range(t):
            e = self.emb(tokens[:, step_tok]).view(b, self.N, self.d)
            h = h + e
            for _ in range(self.inner):
                a_m = self.a * self.mask
                term1 = torch.einsum("ji,bid->bjd", a_m, h)
                V_masked = self.V * self.mask[:, :, None, None]
                vh = torch.einsum("jird,bid->bjir", V_masked, h)
                uv = torch.einsum("jird,bjir->bjd", self.U, vh)
                u = term1 + uv
                h = self.act(torch.einsum("bjd,kd->bjk", u, self.W))
            logits.append(self.head(h.reshape(b, self.D)))
        return torch.stack(logits, dim=1)

    def params(self):
        return sum(p.numel() for p in self.parameters())


def train(data, steps, device, n_cells, d, inner, rank, topology, lr, lr_min, batch, seq, seed,
          activation="gelu", schedule="cosine", warmup=0, weight_decay=0.0, adamw=False):
    torch.manual_seed(seed)
    model = NNTLiteLM(data["vocab"], n_cells=n_cells, d=d, inner_steps=inner, rank=rank,
                      topology=topology, seed=seed, activation=activation).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay) if adamw else \
          torch.optim.Adam(model.parameters(), lr=lr)
    rng = torch.Generator().manual_seed(seed + 1)
    for step in range(steps):
        if warmup > 0 and step < warmup:
            cur_lr = lr * (step + 1) / warmup
        else:
            span = max(1, steps - warmup)
            frac = (step - warmup) / max(1, span - 1)
            if schedule == "cosine":
                cur_lr = lr_min + (lr - lr_min) * 0.5 * (1.0 + math.cos(math.pi * frac))
            elif schedule == "linear":
                cur_lr = lr + (lr_min - lr) * frac
            elif schedule == "invsqrt":
                floor = 2.0 ** -0.5
                shape = ((1.0 + frac) ** -0.5 - floor) / (1.0 - floor)
                cur_lr = lr_min + (lr - lr_min) * shape
            elif schedule == "onecycle":
                if frac < 0.5:
                    cur_lr = lr_min + (lr - lr_min) * (frac / 0.5)
                else:
                    f2 = (frac - 0.5) / 0.5
                    cur_lr = lr_min + (lr - lr_min) * 0.5 * (1.0 + math.cos(math.pi * f2))
            else:
                raise ValueError(schedule)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        x, y = batched(data["train"], batch, seq, rng, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 500 == 0 or step == 0:
            print(f"nnt N={n_cells} d={d} topo={topology} step {step + 1}/{steps} lr {cur_lr:.3g} ce {float(loss):.4f}", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cells", type=int, default=4)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--inner", type=int, default=4)
    ap.add_argument("--rank", type=int, default=1)
    ap.add_argument("--topology", default="full")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.0005)
    ap.add_argument("--lr-min", type=float, default=0.00005)
    ap.add_argument("--schedule", default="cosine")
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--adamw", action="store_true")
    ap.add_argument("--activation", default="gelu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="enwik8_20m.txt")
    ap.add_argument("--tag", default="")
    ap.add_argument("--save", type=str, default="")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    t_load = time.time()
    data = load_bytes(HERE / "data" / args.data)
    load_s = time.time() - t_load
    t0 = time.time()
    model = train(data, args.steps, device, args.n_cells, args.d, args.inner, args.rank,
                  args.topology, args.lr, args.lr_min, args.batch, args.seq, args.seed,
                  activation=args.activation, schedule=args.schedule, warmup=args.warmup,
                  weight_decay=args.weight_decay, adamw=args.adamw)
    if args.save:
        torch.save(model.state_dict(), args.save)
        print(f"saved checkpoint to {args.save}", flush=True)
    va = evaluate(model, data["val"], args.batch, args.seq, device)
    te = evaluate(model, data["test"], args.batch, args.seq, device)
    tag = args.tag or f"nnt_N{args.n_cells}_d{args.d}_topo{args.topology}_{args.steps}"
    rec = {"study": "nnt_lite_bytes_v1", "tag": tag, "vocab": 256, "data": args.data,
           "n_cells": args.n_cells, "d": args.d, "D": args.n_cells * args.d,
           "inner_steps": args.inner, "rank": args.rank, "topology": args.topology,
           "steps": args.steps, "seq": args.seq, "batch": args.batch,
           "lr": args.lr, "lr_min": args.lr_min, "schedule": args.schedule, "warmup": args.warmup,
           "activation": args.activation, "optimizer": "adamw" if args.adamw else "adam",
           "weight_decay": args.weight_decay, "seed": args.seed,
           "params": model.params(), "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
           "wall_seconds": time.time() - t0, "data_load_seconds": load_s, "device": str(device),
           "limits": "Derived architecture (NNT-lite: multiple cells + low-rank communication + shared block). NOT Original ARC; byte-level vocab256; single seed; directional comparison only."}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()