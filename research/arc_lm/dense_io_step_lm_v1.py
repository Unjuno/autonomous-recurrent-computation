"""Flexible dense-transition step-LM with I/O bottleneck variants (derived).

Variant exploration around the Wave-6 finding (inner=1 dense + bottleneck I/O):
  io_mode: both | input_full | head_full | full
  head_nonlin / input_nonlin: GELU inside the bottleneck paths (same params)
  head_init_match: scale head_out weight by sqrt(3) so initial logit variance
                   matches a full nn.Linear(D, vocab) head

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


class DenseIOStepLM(nn.Module):
    def __init__(self, vocab: int, D: int = 400, e: int = 104, inner_steps: int = 1,
                 io_mode: str = "both", norm: str = "rms", seed: int = 0,
                 feedback: float = 1.0, activation: str = "gelu",
                 head_nonlin: bool = False, input_nonlin: bool = False,
                 head_init_match: bool = False):
        super().__init__()
        self.D, self.e, self.inner = int(D), int(e), int(inner_steps)
        self.io_mode = io_mode
        self.feedback = float(feedback)
        self.norm_kind = norm
        self.head_nonlin = bool(head_nonlin)
        self.input_nonlin = bool(input_nonlin)
        if activation == "gelu":
            self.act = F.gelu
        elif activation == "swish":
            self.act = F.silu
        elif activation == "relu2":
            self.act = lambda x: F.relu(x).pow(2)
        else:
            raise ValueError(activation)
        torch.manual_seed(int(seed))
        g = torch.Generator().manual_seed(int(seed))
        # input path
        if io_mode in ("both", "head_full"):
            self.emb_tok = nn.Embedding(vocab, e)
            emb_up = torch.randn(D, e, generator=g) / math.sqrt(max(1, e))
            self.emb_up = nn.Parameter(emb_up)
        elif io_mode in ("input_full", "full"):
            self.emb = nn.Embedding(vocab, D)
        else:
            raise ValueError(io_mode)
        # output path
        if io_mode in ("both", "input_full"):
            self.head_down = nn.Linear(D, e, bias=False)
            self.head_out = nn.Linear(e, vocab)
            if head_init_match:
                with torch.no_grad():
                    self.head_out.weight.mul_(math.sqrt(3.0))
        elif io_mode in ("head_full", "full"):
            self.head = nn.Linear(D, vocab)
        else:
            raise ValueError(io_mode)
        # dense transition
        q, _ = torch.linalg.qr(torch.randn(D, D, generator=g))
        self.W = nn.Parameter(q)
        if norm in ("rms", "layer"):
            self.gamma = nn.Parameter(torch.ones(D))
        u = torch.zeros(D)
        u[0] = 1.0
        self.register_buffer("u", u)
        self._params_override = None

    def _io_params(self):
        if self.io_mode == "both":
            return (self.emb_tok.weight.numel() + self.emb_up.numel() +
                    self.head_down.weight.numel() + self.head_out.weight.numel() +
                    self.head_out.bias.numel())
        if self.io_mode == "input_full":
            return (self.emb.weight.numel() + self.head_down.weight.numel() +
                    self.head_out.weight.numel() + self.head_out.bias.numel())
        if self.io_mode == "head_full":
            return (self.emb_tok.weight.numel() + self.emb_up.numel() +
                    self.head.weight.numel() + self.head.bias.numel())
        return (self.emb.weight.numel() + self.head.weight.numel() +
                self.head.bias.numel())

    def params(self):
        base = self.D * self.D + (self.D if self.norm_kind in ("rms", "layer") else 0)
        return base + self._io_params()

    def mac_per_token(self):
        if self.io_mode == "both":
            io = self.D * self.e + self.D * self.e + self.e * 256
        elif self.io_mode == "input_full":
            io = self.D * self.e + self.e * 256
        elif self.io_mode == "head_full":
            io = self.D * self.e + self.D * 256
        else:
            io = self.D * 256
        return self.inner * self.D * self.D + io

    def _embed(self, tok):
        if self.io_mode in ("both", "head_full"):
            x = self.emb_tok(tok)
            if self.input_nonlin:
                x = self.act(x)
            return x @ self.emb_up.T
        return self.emb(tok)

    def _readout(self, h):
        if self.io_mode in ("both", "input_full"):
            y = self.head_down(h)
            if self.head_nonlin:
                y = self.act(y)
            return self.head_out(y)
        return self.head(h)

    def forward(self, tokens):
        b, t = tokens.shape
        dev = tokens.device
        h = torch.zeros(b, self.D, device=dev)
        logits = []
        for step_tok in range(t):
            h = h + self._embed(tokens[:, step_tok])
            bit = torch.zeros(b, device=dev)
            for _ in range(self.inner):
                z = h @ self.W.T
                z = z + self.feedback * bit[:, None] * self.u[None, :]
                if self.norm_kind == "rms":
                    z = z * torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.gamma
                elif self.norm_kind == "layer":
                    mu = z.mean(dim=-1, keepdim=True)
                    var = z.var(dim=-1, keepdim=True, unbiased=False)
                    z = (z - mu) * torch.rsqrt(var + 1e-5) * self.gamma
                h = self.act(z)
                if self.D > 13:
                    bit = (h[:, 12] - h[:, 13]) / math.sqrt(2.0)
                else:
                    bit = h[:, 0]
            logits.append(self._readout(h))
        return torch.stack(logits, dim=1)


def train_dense_io(data, steps, device, D=400, e=104, inner=1, io_mode="both", norm="rms",
                   lr=0.0005, lr_min=0.00005, batch=16, seq=64, seed=0,
                   feedback=1.0, activation="gelu", clip=1.0, head_nonlin=False,
                   input_nonlin=False, head_init_match=False, verbose=True):
    torch.manual_seed(seed)
    model = DenseIOStepLM(data["vocab"], D=D, e=e, inner_steps=inner, io_mode=io_mode,
                          norm=norm, seed=seed, feedback=feedback, activation=activation,
                          head_nonlin=head_nonlin, input_nonlin=input_nonlin,
                          head_init_match=head_init_match).to(device)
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
            print(f"dense_io D={D} e={e} in={inner} mode={io_mode} norm={norm} "
                  f"hnl={head_nonlin} inl={input_nonlin} hs={head_init_match} "
                  f"step {step + 1}/{steps} ce {float(loss):.4f}", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--D", type=int, default=400)
    ap.add_argument("--e", type=int, default=104)
    ap.add_argument("--inner", type=int, default=1)
    ap.add_argument("--io-mode", default="both")
    ap.add_argument("--norm", default="rms")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.0005)
    ap.add_argument("--lr-min", type=float, default=0.00005)
    ap.add_argument("--head-nonlin", action="store_true")
    ap.add_argument("--input-nonlin", action="store_true")
    ap.add_argument("--head-init-match", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    t0 = time.time()
    model = train_dense_io(data, args.steps, device, D=args.D, e=args.e, inner=args.inner,
                           io_mode=args.io_mode, norm=args.norm, lr=args.lr,
                           lr_min=args.lr_min, batch=args.batch, seq=args.seq, seed=args.seed,
                           head_nonlin=args.head_nonlin, input_nonlin=args.input_nonlin,
                           head_init_match=args.head_init_match)
    va = evaluate(model, data["val"], args.batch, args.seq, device)
    te = evaluate(model, data["test"], args.batch, args.seq, device)
    tag = args.tag or f"dense_io_D{args.D}_e{args.e}_in{args.inner}_{args.io_mode}_{args.norm}"
    rec = {"study": "dense_io_step_lm_v1", "tag": tag, "vocab": 256, "D": args.D, "e": args.e,
           "inner_steps": args.inner, "io_mode": args.io_mode, "norm": args.norm,
           "head_nonlin": args.head_nonlin, "input_nonlin": args.input_nonlin,
           "head_init_match": args.head_init_match, "steps": args.steps, "seq": args.seq,
           "batch": args.batch, "lr": args.lr, "lr_min": args.lr_min, "seed": args.seed,
           "params": model.params(), "mac_per_token_approx": model.mac_per_token(),
           "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
           "wall_seconds": time.time() - t0, "device": str(device),
           "limits": "Derived architecture (dense transition with I/O bottleneck variants); NOT Original ARC; single seed; short-horizon comparison."}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()
