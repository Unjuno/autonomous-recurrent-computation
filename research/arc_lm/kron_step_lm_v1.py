"""Kronecker / tensor-train factorized dense recurrence step-LM (derived architecture).

Parameter-based efficiency idea:
  State is reshaped to a matrix H (P x Q), D = P*Q.
  Transition applies a sum of k Kronecker products:
      z = sum_m A_m H B_m^T
  Parameter count for the transition is only k*(P^2 + Q^2) instead of D^2,
  and MAC per inner step is k*D*(P+Q) instead of D^2, while the operator can
  still be full rank / non-separable when k > 1 (tensor-train operator).

Optionally embedding/head are bottlenecked through a small dim e:
  token -> R^e -> R^D ; state -> R^e -> vocab logits.

Derived architecture only; NOT Original ARC.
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


def factorize(D: int):
    # pick a balanced factor pair close to sqrt(D)
    best = None
    for p in range(int(math.isqrt(D)), 0, -1):
        if D % p == 0:
            q = D // p
            if best is None or abs(p - q) < abs(best[0] - best[1]):
                best = (p, q)
            if p <= q:
                break
    return best


class KronStepLM(nn.Module):
    def __init__(self, vocab: int, width: int = 512, terms: int = 2, inner_steps: int = 2,
                 seed: int = 0, feedback: float = 1.0, activation: str = "gelu",
                 norm: str = "none", e: int = 0, init_scale: float = None,
                 factors: tuple | None = None):
        super().__init__()
        self.width, self.terms, self.inner, self.feedback = int(width), int(terms), int(inner_steps), float(feedback)
        self.norm_kind = norm
        if factors is None:
            factors = factorize(width)
            if factors[0] * factors[1] != width:
                raise ValueError(f"width {width} has no factorization")
            # allow explicit override using nearest exact pair from CLI
        self.P, self.Q = int(factors[0]), int(factors[1])
        self.act = F.gelu
        self.e = int(e)
        if e and e < width:
            self.emb_tok = nn.Embedding(vocab, e)
            self.emb_up = nn.Linear(e, width, bias=False)
            self.head_down = nn.Linear(width, e, bias=False)
            self.head_out = nn.Linear(e, vocab)
            self.bottleneck = True
        else:
            self.emb = nn.Embedding(vocab, width)
            self.head = nn.Linear(width, vocab)
            self.bottleneck = False
        g = torch.Generator().manual_seed(int(seed) + 7)
        s = (1.0 / math.sqrt(max(1, terms))) if init_scale is None else float(init_scale)
        self.A = nn.ParameterList()
        self.B = nn.ParameterList()
        for _ in range(self.terms):
            qa, _ = torch.linalg.qr(torch.randn(self.P, self.P, generator=g))
            qb, _ = torch.linalg.qr(torch.randn(self.Q, self.Q, generator=g))
            self.A.append(nn.Parameter(qa * s))
            self.B.append(nn.Parameter(qb * s))
        if norm in ("rms", "layer"):
            self.gamma = nn.Parameter(torch.ones(width))
        u = torch.zeros(width)
        u[0] = 1.0
        self.register_buffer("u", u)

    def _norm(self, x):
        if self.norm_kind == "rms":
            y = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        elif self.norm_kind == "layer":
            mu = x.mean(dim=-1, keepdim=True)
            var = x.var(dim=-1, keepdim=True, unbiased=False)
            y = (x - mu) * torch.rsqrt(var + 1e-5)
        else:
            return x
        return y * self.gamma

    def _kron_apply(self, h):
        b = h.shape[0]
        H = h.view(b, self.P, self.Q)
        z = None
        for A, B in zip(self.A, self.B):
            y = torch.matmul(torch.matmul(A, H), B.transpose(0, 1))
            z = y if z is None else z + y
        return z.reshape(b, self.P * self.Q)

    def forward(self, tokens):
        b, t = tokens.shape
        dev = tokens.device
        h = torch.zeros(b, self.width, device=dev)
        logits = []
        for step_tok in range(t):
            if self.bottleneck:
                h = h + self.emb_up(self.emb_tok(tokens[:, step_tok]))
            else:
                h = h + self.emb(tokens[:, step_tok])
            bit = torch.zeros(b, device=dev)
            for _ in range(self.inner):
                z = self._kron_apply(h)
                z = z + self.feedback * bit[:, None] * self.u[None, :]
                z = self._norm(z)
                h = self.act(z)
                bit = (h[:, 12] - h[:, 13]) / math.sqrt(2.0) if self.width > 13 else h[:, 0]
            if self.bottleneck:
                logits.append(self.head_out(self.head_down(h)))
            else:
                logits.append(self.head(h))
        return torch.stack(logits, dim=1)

    def params(self):
        return sum(p.numel() for p in self.parameters())

    def mac_per_token(self):
        trans = self.inner * self.terms * self.width * (self.P + self.Q)
        if self.bottleneck:
            io = 2 * self.width * self.e + self.e * 256
        else:
            io = self.width * 256
        return trans + io


def train_kron(data, steps, device, width=512, terms=2, inner=2, lr=0.0005, lr_min=0.00005,
               batch=16, seq=64, seed=0, norm="none", e=0, activation="gelu",
               feedback=1.0, clip=1.0, init_scale=None, factors=None, verbose=False):
    torch.manual_seed(seed)
    model = KronStepLM(data["vocab"], width=width, terms=terms, inner_steps=inner, seed=seed,
                       feedback=feedback, activation=activation, norm=norm, e=e,
                       init_scale=init_scale, factors=factors).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = torch.Generator().manual_seed(seed + 1)
    for step in range(steps):
        frac = step / max(1, steps - 1)
        cur_lr = lr_min + (lr - lr_min) * 0.5 * (1.0 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = cur_lr
        x, y = batched(data["train"], batch, seq, rng, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        if clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        if verbose and ((step + 1) % 500 == 0 or step == 0):
            print(f"kron w={width} k={terms} e={e} norm={norm} step {step + 1}/{steps} "
                  f"ce {float(loss):.4f}", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--terms", type=int, default=2)
    ap.add_argument("--e", type=int, default=0)
    ap.add_argument("--inner", type=int, default=2)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.0005)
    ap.add_argument("--lr-min", type=float, default=0.00005)
    ap.add_argument("--norm", default="rms")
    ap.add_argument("--feedback", type=float, default=1.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--factors", type=str, default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    factors = tuple(int(x) for x in args.factors.split("x")) if args.factors else None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    t0 = time.time()
    model = train_kron(data, args.steps, device, width=args.width, terms=args.terms,
                       inner=args.inner, lr=args.lr, lr_min=args.lr_min, batch=args.batch,
                       seq=args.seq, seed=args.seed, norm=args.norm, e=args.e,
                       feedback=args.feedback, clip=args.clip, factors=factors)
    va = evaluate(model, data["val"], args.batch, args.seq, device)
    te = evaluate(model, data["test"], args.batch, args.seq, device)
    tag = args.tag or f"kron_w{args.width}_k{args.terms}_e{args.e}_{args.norm}_{args.steps}"
    rec = {"study": "kron_step_lm_v1", "tag": tag, "vocab": 256, "width": args.width,
           "factors": [model.P, model.Q], "terms": args.terms, "e": args.e,
           "inner_steps": args.inner, "steps": args.steps, "seq": args.seq, "batch": args.batch,
           "lr": args.lr, "lr_min": args.lr_min, "norm": args.norm, "feedback": args.feedback,
           "clip": args.clip, "seed": args.seed, "params": model.params(),
           "mac_per_token_approx": model.mac_per_token(), "val_ce": va, "val_bpc": bpc(va),
           "test_ce": te, "test_bpc": bpc(te), "wall_seconds": time.time() - t0,
           "device": str(device),
           "limits": "Derived architecture (Kronecker/tensor-train factorized dense transition step-LM); NOT Original ARC; single seed; short-horizon comparison."}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()
