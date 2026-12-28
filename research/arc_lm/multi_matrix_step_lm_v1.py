"""Dense step-LM with a small set of untied/cycled dense transition matrices.

Derived architecture:
  full untied embedding/head, RMSNorm on preactivation, GELU, feedback bit.
  inner steps cycle through n_mats independent dense D x D matrices:
      W_0, W_1, ..., W_{n_mats-1}, W_0, ...
  This spends the parameter budget on matrix diversity as well as recurrence
  depth: e.g. D273 inner3 pair (2 dense matrices) fills both params and MAC,
  D240 inner4 triple (3 dense matrices) fills params, D325 inner2 tied is the
  earlier best control (1 matrix reused twice).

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


class MultiMatrixStepLM(nn.Module):
    def __init__(self, vocab: int, D: int = 273, n_mats: int = 2, inner_steps: int = 3,
                 norm: str = "rms", seed: int = 0, feedback: float = 1.0,
                 activation: str = "gelu", e: int = 0, head_nonlin: bool = False,
                 tie_io: bool = False, residual: bool = False,
                 emb_scale: float = 1.0, cycle_continuous: bool = False,
                 n_mats_override=None):
        super().__init__()
        self.D, self.inner, self.n_mats = int(D), int(inner_steps), int(n_mats)
        self.feedback = float(feedback)
        self.norm_kind = norm
        self.e = int(e)
        self.bottleneck_head = bool(self.e and self.e < self.D)
        self.head_nonlin = bool(head_nonlin)
        self.tie_io = bool(tie_io and not self.bottleneck_head)
        self.residual = bool(residual)
        self.emb_scale = float(emb_scale)
        self.cycle_continuous = bool(cycle_continuous)
        if activation == "gelu":
            self.act = F.gelu
        elif activation == "swish":
            self.act = F.silu
        elif activation == "relu2":
            self.act = lambda x: F.relu(x).pow(2)
        else:
            raise ValueError(activation)
        g = torch.Generator().manual_seed(int(seed))
        self.emb = nn.Embedding(vocab, self.D)
        if self.bottleneck_head:
            self.head_down = nn.Linear(self.D, self.e, bias=False)
            self.head_out = nn.Linear(self.e, vocab)
        else:
            self.head = nn.Linear(self.D, vocab)
            if self.tie_io:
                self.head.weight = self.emb.weight
        # independent orthogonal dense transitions
        mats = []
        for _ in range(self.n_mats):
            q, _ = torch.linalg.qr(torch.randn(self.D, self.D, generator=g))
            mats.append(q)
        self.W = nn.Parameter(torch.stack(mats, 0))  # (n_mats, D, D)
        if norm in ("rms", "layer"):
            self.gamma = nn.Parameter(torch.ones(self.D))
        u = torch.zeros(self.D)
        u[0] = 1.0
        self.register_buffer("u", u)

    def params(self):
        # W (M*D^2) + embedding (256*D) + gamma (D, if norm) + head
        base = self.n_mats * self.D * self.D + 256 * self.D
        if self.norm_kind in ("rms", "layer"):
            base += self.D
        if self.bottleneck_head:
            base += self.D * self.e + 256 * self.e + 256
        elif self.tie_io:
            base += 256
        else:
            base += 256 * self.D + 256
        return base

    def mac_per_token(self):
        head_mac = (self.D * self.e + 256 * self.e) if self.bottleneck_head else 256 * self.D
        return self.inner * self.D * self.D + head_mac

    def forward(self, tokens):
        b, t = tokens.shape
        dev = tokens.device
        h = torch.zeros(b, self.D, device=dev)
        logits = []
        for step_tok in range(t):
            h = h + self.emb_scale * self.emb(tokens[:, step_tok])
            bit = torch.zeros(b, device=dev)
            phase = step_tok * self.inner if self.cycle_continuous else 0
            for i in range(self.inner):
                Wi = self.W[(phase + i) % self.n_mats]
                z = h @ Wi.T
                z = z + self.feedback * bit[:, None] * self.u[None, :]
                if self.norm_kind == "rms":
                    z = z * torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.gamma
                elif self.norm_kind == "layer":
                    mu = z.mean(dim=-1, keepdim=True)
                    var = z.var(dim=-1, keepdim=True, unbiased=False)
                    z = (z - mu) * torch.rsqrt(var + 1e-5) * self.gamma
                a = self.act(z)
                h = h + a if self.residual else a
                if self.D > 13:
                    bit = (h[:, 12] - h[:, 13]) / math.sqrt(2.0)
                else:
                    bit = h[:, 0]
            if self.bottleneck_head:
                y = self.head_down(h)
                if self.head_nonlin:
                    y = self.act(y)
                logits.append(self.head_out(y))
            else:
                logits.append(self.head(h))
        return torch.stack(logits, dim=1)


def train_multi(data, steps, device, D=273, n_mats=2, inner=3, norm="rms",
                lr=0.0005, lr_min=0.00005, batch=16, seq=64, seed=0,
                feedback=1.0, activation="gelu", clip=1.0, verbose=True):
    torch.manual_seed(seed)
    model = MultiMatrixStepLM(data["vocab"], D=D, n_mats=n_mats, inner_steps=inner,
                              norm=norm, seed=seed, feedback=feedback,
                              activation=activation).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = torch.Generator().manual_seed(seed + 1)
    for step in range(steps):
        frac = step / max(1, steps - 1)
        cur_lr = lr_min + (lr - lr_min) * 0.5 * (1.0 + math.cos(math.pi * frac))
        for gp in opt.param_groups:
            gp["lr"] = cur_lr
        x, y = batched(data["train"], batch, seq, rng, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        if clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        if verbose and ((step + 1) % 500 == 0 or step == 0):
            print(f"mm D={D} mats={n_mats} in={inner} norm={norm} "
                  f"step {step + 1}/{steps} ce {float(loss):.4f}", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--D", type=int, default=273)
    ap.add_argument("--mats", type=int, default=2)
    ap.add_argument("--inner", type=int, default=3)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.0005)
    ap.add_argument("--lr-min", type=float, default=0.00005)
    ap.add_argument("--norm", default="rms")
    ap.add_argument("--activation", default="gelu")
    ap.add_argument("--feedback", type=float, default=1.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    t0 = time.time()
    model = train_multi(data, args.steps, device, D=args.D, n_mats=args.mats,
                        inner=args.inner, norm=args.norm, lr=args.lr,
                        lr_min=args.lr_min, batch=args.batch, seq=args.seq,
                        seed=args.seed, feedback=args.feedback,
                        activation=args.activation, clip=args.clip)
    va = evaluate(model, data["val"], args.batch, args.seq, device)
    te = evaluate(model, data["test"], args.batch, args.seq, device)
    tag = args.tag or f"mm_step_lm_v1_D{args.D}_m{args.mats}_in{args.inner}_{args.norm}_{args.steps}"
    rec = {"study": "multi_matrix_step_lm_v1", "tag": tag, "vocab": 256,
           "D": args.D, "n_mats": args.mats, "inner_steps": args.inner,
           "norm": args.norm, "activation": args.activation, "feedback": args.feedback,
           "clip": args.clip, "steps": args.steps, "seq": args.seq, "batch": args.batch,
           "lr": args.lr, "lr_min": args.lr_min, "seed": args.seed,
           "params": model.params(), "mac_per_token_approx": model.mac_per_token(),
           "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
           "wall_seconds": time.time() - t0, "device": str(device),
           "limits": "Derived architecture (dense transition cycle of n_mats independent matrices, full untied I/O); NOT Original ARC; single seed; short-horizon comparison."}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()
