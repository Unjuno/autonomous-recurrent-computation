"""Decoupled state-capacity / parameter-capacity step-LM (derived architecture).

Key hypothesis from NNT: "parameter capacity and state capacity are different".
Here the state dimension D can be much larger than the transition rank r:

    W = A B,  A in R^{D x r},  B in R^{r x D}     (or W = aI + AB)
    emb: token -> R^e -> R^D        (low-rank embedding)
    head: R^D -> R^e -> vocab       (low-rank head)

So D (stored state per token) is decoupled from parameters (~2Dr) and MAC (~2Dr).
This is the parameter-based efficiency frontier: wide state at low parameter and
compute cost.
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


def _orth_lowrank(D: int, r: int, g: torch.Generator, scale: float = 1.0):
    qa, _ = torch.linalg.qr(torch.randn(D, r, generator=g))
    qb, _ = torch.linalg.qr(torch.randn(D, r, generator=g))
    A = qa * scale          # D x r, orthonormal columns (times scale)
    B = qb.T                # r x D, orthonormal rows
    return A, B


class DecoupledStepLM(nn.Module):
    def __init__(self, vocab: int, D: int = 2048, rank: int = 64, e: int = 64,
                 inner_steps: int = 2, seed: int = 0, feedback: float = 1.0,
                 activation: str = "gelu", param: str = "lowrank",
                 norm: str = "none"):
        super().__init__()
        self.D, self.rank, self.inner, self.feedback = int(D), int(rank), int(inner_steps), float(feedback)
        self.param = param
        self.norm_kind = norm
        if activation == "gelu":
            self.act = F.gelu
        elif activation == "swish":
            self.act = F.silu
        else:
            raise ValueError(activation)
        g = torch.Generator().manual_seed(int(seed))
        self.emb_tok = nn.Embedding(vocab, e)
        emb_up = torch.randn(self.D, e, generator=g) / math.sqrt(max(1, e))
        self.emb_up = nn.Parameter(emb_up)
        self.head_down = nn.Linear(self.D, e, bias=False)
        self.head_out = nn.Linear(e, vocab)
        if param in ("lowrank", "bottleneck"):
            A, B = _orth_lowrank(self.D, self.rank, g)
            self.A = nn.Parameter(A)
            self.B = nn.Parameter(B)
        elif param == "identity_lowrank":
            A, B = _orth_lowrank(self.D, self.rank, g, scale=0.1)
            self.a = nn.Parameter(torch.tensor(1.0))
            self.A = nn.Parameter(A)
            self.B = nn.Parameter(B)
        elif param == "dense":
            q, _ = torch.linalg.qr(torch.randn(self.D, self.D, generator=g))
            self.W = nn.Parameter(q)
        else:
            raise ValueError(param)
        if norm == "rms":
            self.gamma = nn.Parameter(torch.ones(self.D))
        u = torch.zeros(self.D)
        u[0] = 1.0
        self.register_buffer("u", u)

    def forward(self, tokens):
        b, t = tokens.shape
        dev = tokens.device
        h = torch.zeros(b, self.D, device=dev)
        logits = []
        for step_tok in range(t):
            e = self.emb_tok(tokens[:, step_tok])
            h = h + e @ self.emb_up.T
            bit = torch.zeros(b, device=dev)
            for _ in range(self.inner):
                if self.param == "dense":
                    z = h @ self.W.T
                elif self.param == "bottleneck":
                    # nonlinear hidden layer in r dims: D -> r -> D
                    z = self.act(h @ self.B.T) @ self.A.T
                else:
                    # efficient low-rank product: h @ B^T @ A^T
                    z = (h @ self.B.T) @ self.A.T
                    if self.param == "identity_lowrank":
                        z = z + self.a * h
                z = z + self.feedback * bit[:, None] * self.u[None, :]
                if self.norm_kind == "rms":
                    z = z * torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.gamma
                h = self.act(z)
                bit = (h[:, 12] - h[:, 13]) / math.sqrt(2.0)
            logits.append(self.head_out(self.head_down(h)))
        return torch.stack(logits, dim=1)

    def params(self):
        return sum(p.numel() for p in self.parameters())

    def mac_per_token(self):
        emb = self.D * self.emb_tok.embedding_dim
        head = self.head_down.in_features * self.head_down.out_features + self.head_out.in_features * self.head_out.out_features
        if self.param == "dense":
            w = self.D * self.D
        else:
            w = 2 * self.D * self.A.shape[1] + (self.D if self.param == "identity_lowrank" else 0)
            # bottleneck/linear factorization both cost ~2*D*r per step
        return self.inner * w + emb + head


def train_decoupled(data, steps, device, D=2048, rank=64, e=64, inner=2, lr=0.0005,
                    lr_min=0.00005, batch=16, seq=64, seed=0, param="lowrank",
                    norm="none", activation="gelu", feedback=1.0, clip=1.0, verbose=True):
    torch.manual_seed(seed)
    model = DecoupledStepLM(data["vocab"], D=D, rank=rank, e=e, inner_steps=inner, seed=seed,
                            feedback=feedback, activation=activation, param=param,
                            norm=norm).to(device)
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
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        if verbose and ((step + 1) % 500 == 0 or step == 0):
            print(f"dec D={D} r={rank} e={e} norm={norm} step {step + 1}/{steps} ce {float(loss):.4f}", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--D", type=int, default=2048)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--e", type=int, default=64)
    ap.add_argument("--inner", type=int, default=2)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.0005)
    ap.add_argument("--lr-min", type=float, default=0.00005)
    ap.add_argument("--param", default="lowrank")
    ap.add_argument("--norm", default="none")
    ap.add_argument("--activation", default="gelu")
    ap.add_argument("--feedback", type=float, default=1.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", type=str, default="")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    t0 = time.time()
    model = train_decoupled(data, args.steps, device, D=args.D, rank=args.rank, e=args.e,
                            inner=args.inner, lr=args.lr, lr_min=args.lr_min, batch=args.batch,
                            seq=args.seq, seed=args.seed, param=args.param, norm=args.norm,
                            activation=args.activation, feedback=args.feedback, clip=args.clip)
    if args.save:
        torch.save(model.state_dict(), args.save)
    va = evaluate(model, data["val"], args.batch, args.seq, device)
    te = evaluate(model, data["test"], args.batch, args.seq, device)
    tag = args.tag or f"decoupled_D{args.D}_r{args.rank}_e{args.e}_{args.param}_{args.norm}_{args.steps}"
    rec = {"study": "decoupled_step_lm_v1", "tag": tag, "vocab": 256, "D": args.D,
           "rank": args.rank, "e": args.e, "inner_steps": args.inner, "steps": args.steps,
           "seq": args.seq, "batch": args.batch, "lr": args.lr, "lr_min": args.lr_min,
           "param": args.param, "norm": args.norm, "activation": args.activation,
           "feedback": args.feedback, "seed": args.seed, "params": model.params(),
           "mac_per_token_approx": model.mac_per_token(), "val_ce": va, "val_bpc": bpc(va),
           "test_ce": te, "test_bpc": bpc(te), "wall_seconds": time.time() - t0,
           "device": str(device),
           "limits": "Derived architecture (decoupled wide-state low-rank step-LM); NOT Original ARC; single seed; short-horizon relative comparison."}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()