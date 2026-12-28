"""Structured full-rank transition step-LM: Butterfly and Monarch mixes (derived).

Both are full-rank structured linear transitions with O(D log D) or O(D sqrt D)
parameters and MACs, preserving the state-memory property that low-rank W=AB
loses (see memory_capacity_sim_v2).

- butterfly: log2(D) stages of learned 2x2 mixes across pairs with stride 2^l.
  Params 2*D*log2(D); MAC per transition ~ 2*D*log2(D).
- monarch: two block-diagonal layers separated by a reshape/transpose permutation,
  with block sizes b and g=D/b (b ~ sqrt(D)). Params D*(b+g); MAC D*(b+g).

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


def _orth2x2_angles(g: torch.Generator, n: int):
    theta = torch.rand(n, generator=g) * (2 * math.pi)
    return torch.cos(theta), torch.sin(theta)


class StructuredStepLM(nn.Module):
    def __init__(self, vocab: int, width: int = 512, mix: str = "butterfly",
                 block: int = 16, inner_steps: int = 2, seed: int = 0,
                 feedback: float = 1.0, norm: str = "none", e: int = 0):
        super().__init__()
        self.width, self.inner, self.feedback = int(width), int(inner_steps), float(feedback)
        self.mix = mix
        self.norm_kind = norm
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
        g = torch.Generator().manual_seed(int(seed) + 11)
        if mix == "butterfly":
            n = width & (width - 1)
            if n != 0:
                raise ValueError("butterfly width must be a power of two")
            self.stages = int(math.log2(width))
            self.M = nn.ParameterList()
            for _ in range(self.stages):
                c, s = _orth2x2_angles(g, width // 2)
                # general 2x2 mix per pair, initialized as a rotation
                m = torch.stack([c, -s, s, c], dim=-1)  # (D/2, 4)
                self.M.append(nn.Parameter(m))
        elif mix == "monarch":
            if width % block != 0:
                raise ValueError("block must divide width")
            self.b = int(block)
            self.g = width // self.b
            # factors: (g, b, b) and (b, g, g)
            W1 = torch.empty(self.g, self.b, self.b)
            for i in range(self.g):
                q, _ = torch.linalg.qr(torch.randn(self.b, self.b, generator=g))
                W1[i] = q
            W2 = torch.empty(self.b, self.g, self.g)
            for i in range(self.b):
                q, _ = torch.linalg.qr(torch.randn(self.g, self.g, generator=g))
                W2[i] = q
            self.W1 = nn.Parameter(W1)
            self.W2 = nn.Parameter(W2)
        else:
            raise ValueError(mix)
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

    def _mix(self, h):
        bsz = h.shape[0]
        if self.mix == "butterfly":
            x = h
            for l in range(self.stages):
                s = 1 << l
                G = self.width // (2 * s)
                xr = x.view(bsz, G, 2, s)
                x0, x1 = xr[:, :, 0, :], xr[:, :, 1, :]
                m = self.M[l].view(1, G, s, 4)
                y0 = m[..., 0] * x0 + m[..., 1] * x1
                y1 = m[..., 2] * x0 + m[..., 3] * x1
                x = torch.stack([y0, y1], dim=2).view(bsz, self.width)
            return x
        # monarch
        x = h.view(bsz, self.g, self.b)
        y = torch.einsum("ngk,gkj->ngj", x, self.W1)
        z = y.view(bsz, self.g, self.b).transpose(1, 2).contiguous().view(bsz, self.b, self.g)
        w = torch.einsum("nbl,blk->nbk", z, self.W2)
        return w.reshape(bsz, self.width)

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
                z = self._mix(h)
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
        if self.mix == "butterfly":
            trans = self.inner * 4 * (self.width // 2) * self.stages  # 4 mult per pair per stage
        else:
            trans = self.inner * (self.g * self.b * self.b + self.b * self.g * self.g)
        if self.bottleneck:
            io = 2 * self.width * self.e + self.e * 256
        else:
            io = self.width * 256
        return trans + io


def train_struct(data, steps, device, width=512, mix="butterfly", block=16, inner=2,
                 lr=0.0005, lr_min=0.00005, batch=16, seq=64, seed=0, norm="rms",
                 e=0, feedback=1.0, clip=1.0, verbose=False):
    torch.manual_seed(seed)
    model = StructuredStepLM(data["vocab"], width=width, mix=mix, block=block,
                             inner_steps=inner, seed=seed, feedback=feedback,
                             norm=norm, e=e).to(device)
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
            print(f"struct {mix} w={width} b={block} in={inner} e={e} norm={norm} "
                  f"step {step + 1}/{steps} ce {float(loss):.4f}", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--mix", default="butterfly")
    ap.add_argument("--block", type=int, default=16)
    ap.add_argument("--e", type=int, default=0)
    ap.add_argument("--inner", type=int, default=2)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.0005)
    ap.add_argument("--lr-min", type=float, default=0.00005)
    ap.add_argument("--norm", default="rms")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    t0 = time.time()
    model = train_struct(data, args.steps, device, width=args.width, mix=args.mix,
                         block=args.block, inner=args.inner, lr=args.lr, lr_min=args.lr_min,
                         batch=args.batch, seq=args.seq, seed=args.seed, norm=args.norm,
                         e=args.e)
    va = evaluate(model, data["val"], args.batch, args.seq, device)
    te = evaluate(model, data["test"], args.batch, args.seq, device)
    tag = args.tag or f"struct_{args.mix}_w{args.width}_b{args.block}_in{args.inner}_e{args.e}_{args.norm}_{args.steps}"
    rec = {"study": "structured_step_lm_v1", "tag": tag, "vocab": 256, "width": args.width,
           "mix": args.mix, "block": args.block, "e": args.e, "inner_steps": args.inner,
           "steps": args.steps, "seq": args.seq, "batch": args.batch, "lr": args.lr,
           "lr_min": args.lr_min, "norm": args.norm, "seed": args.seed,
           "params": model.params(), "mac_per_token_approx": model.mac_per_token(),
           "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
           "wall_seconds": time.time() - t0, "device": str(device),
           "limits": "Derived architecture (structured full-rank transition: butterfly/monarch); NOT Original ARC; single seed; short-horizon comparison."}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()
