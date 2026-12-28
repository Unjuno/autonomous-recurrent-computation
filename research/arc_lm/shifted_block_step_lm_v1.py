"""Shifted-block (block-diagonal + fixed permutation) full-rank transition step-LM.

Derived architecture:
  state h in R^D, reshape to (g, b) blocks (D = g*b).
  One transition step: z = roll(blockdiag(W_1..W_g) h, shift).
  Parameters: g*b*b = D*b (e.g. D=512,b=64 -> 32,768; 8x fewer than dense).
  MAC per step: D*b (one grouped block matmul; roll ~D elementwise/permutation).
  Each W_i is full-rank dense b x b, initialized orthogonal -> the whole operator
  is a product of a permutation and an orthogonal block matrix (full rank, no
  low-rank subspace collapse). Shifted blocks mix globally across inner steps and
  across token time. Full (untied) embedding/head can be kept within both targets
  at D=512 with inner up to 4 (b=64) or 9 (b=32), i.e. parameter reuse via depth.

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


class ShiftedBlockStepLM(nn.Module):
    def __init__(self, vocab: int, width: int = 512, block: int = 64,
                 inner_steps: int = 4, seed: int = 0, feedback: float = 1.0,
                 activation: str = "gelu", norm: str = "none", e: int = 0,
                 shift: int = 1):
        super().__init__()
        self.width, self.block, self.inner = int(width), int(block), int(inner_steps)
        if self.width % self.block != 0:
            raise ValueError("block must divide width")
        self.g = self.width // self.block
        self.feedback = float(feedback)
        self.norm_kind = norm
        self.shift = int(shift)
        if activation == "gelu":
            self.act = F.gelu
        elif activation == "swish":
            self.act = F.silu
        elif activation == "relu2":
            self.act = lambda x: F.relu(x).pow(2)
        else:
            raise ValueError(activation)
        self.e = int(e)
        if e and e < width:
            self.emb_tok = nn.Embedding(vocab, e)
            self.emb_up = nn.Parameter(torch.randn(width, e) / math.sqrt(max(1, e)))
            self.head_down = nn.Linear(width, e, bias=False)
            self.head_out = nn.Linear(e, vocab)
            self.bottleneck = True
        else:
            self.emb = nn.Embedding(vocab, width)
            self.head = nn.Linear(width, vocab)
            self.bottleneck = False
        g = torch.Generator().manual_seed(int(seed) + 3)
        blocks = []
        for _ in range(self.g):
            q, _ = torch.linalg.qr(torch.randn(self.block, self.block, generator=g))
            blocks.append(q)
        self.W = nn.Parameter(torch.stack(blocks, 0))  # (g, b, b)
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

    def _transition(self, h):
        bsz = h.shape[0]
        x = h.view(bsz, self.g, self.block)
        # y[b, i, :] = W_i @ x[b, i, :]
        y = torch.einsum("bgi,gij->bgj", x, self.W)
        y = y.reshape(bsz, self.width)
        if self.shift:
            y = torch.roll(y, shifts=self.shift, dims=-1)
        return y

    def forward(self, tokens):
        b, t = tokens.shape
        dev = tokens.device
        h = torch.zeros(b, self.width, device=dev)
        logits = []
        for step_tok in range(t):
            if self.bottleneck:
                h = h + self.emb_tok(tokens[:, step_tok]) @ self.emb_up.T
            else:
                h = h + self.emb(tokens[:, step_tok])
            bit = torch.zeros(b, device=dev)
            for _ in range(self.inner):
                z = self._transition(h)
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
        trans = self.inner * (self.width * self.block + self.width)  # block matmul + roll
        if self.bottleneck:
            io = self.width * self.e + self.width * self.e + self.e * 256
        else:
            io = self.width * 256  # head; embedding lookup counted 0 MAC
        return trans + io


def train_sb(data, steps, device, width=512, block=64, inner=4, lr=0.0005,
             lr_min=0.00005, batch=16, seq=64, seed=0, norm="rms", e=0,
             activation="gelu", feedback=1.0, clip=1.0, shift=1, verbose=True):
    torch.manual_seed(seed)
    model = ShiftedBlockStepLM(data["vocab"], width=width, block=block,
                               inner_steps=inner, seed=seed, feedback=feedback,
                               activation=activation, norm=norm, e=e, shift=shift).to(device)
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
            print(f"sb D={width} b={block} in={inner} e={e} norm={norm} shift={shift} "
                  f"step {step + 1}/{steps} ce {float(loss):.4f}", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--e", type=int, default=0)
    ap.add_argument("--inner", type=int, default=4)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.0005)
    ap.add_argument("--lr-min", type=float, default=0.00005)
    ap.add_argument("--norm", default="rms")
    ap.add_argument("--activation", default="gelu")
    ap.add_argument("--shift", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    t0 = time.time()
    model = train_sb(data, args.steps, device, width=args.width, block=args.block,
                     inner=args.inner, lr=args.lr, lr_min=args.lr_min, batch=args.batch,
                     seq=args.seq, seed=args.seed, norm=args.norm, e=args.e,
                     activation=args.activation, shift=args.shift)
    va = evaluate(model, data["val"], args.batch, args.seq, device)
    te = evaluate(model, data["test"], args.batch, args.seq, device)
    tag = args.tag or f"sb_D{args.width}_b{args.block}_in{args.inner}_e{args.e}_{args.norm}_{args.steps}"
    rec = {"study": "shifted_block_step_lm_v1", "tag": tag, "vocab": 256,
           "width": args.width, "block": args.block, "inner_steps": args.inner,
           "e": args.e, "shift": args.shift, "steps": args.steps, "seq": args.seq,
           "batch": args.batch, "lr": args.lr, "lr_min": args.lr_min, "norm": args.norm,
           "activation": args.activation, "seed": args.seed, "params": model.params(),
           "mac_per_token_approx": model.mac_per_token(), "val_ce": va, "val_bpc": bpc(va),
           "test_ce": te, "test_bpc": bpc(te), "wall_seconds": time.time() - t0,
           "device": str(device),
           "limits": "Derived architecture (block-diagonal transition + fixed cyclic permutation; shifted-block recurrence); NOT Original ARC; single seed; short-horizon comparison."}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()
