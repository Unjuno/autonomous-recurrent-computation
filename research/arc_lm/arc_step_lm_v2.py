"""ARC step-loop LM v2: v1 plus an optional spectral-norm constraint on W (optimization-side).

The "step is the token" architecture: one dense shared W, synchronous updates,
and at every step the fixed scalar readout (h[12]-h[13])/sqrt(2) is produced and
fed back into the next step's preactivation (fixed feedback vector e0, no
learnable gates, no attention, no KV cache - the carried state h of width w is
the entire memory, so cost per token is O(w^2) compute and O(w) memory).
A token is decoded from the 10 step bits by a fixed nearest-code softmax; a
linear decoder maps the final state to vocabulary logits.

This script compares feedback on/off at fixed width/steps on tiny Shakespeare.
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from arc_lm_v1 import load_data, batched, bpc, evaluate  # noqa: E402

RESULTS = ROOT / "results"


class ARCStepLM(nn.Module):
    def __init__(self, vocab: int, width: int = 64, inner_steps: int = 10, seed: int = 0, feedback: float = 1.0):
        super().__init__()
        self.width, self.inner, self.feedback = int(width), int(inner_steps), float(feedback)
        self.emb = nn.Embedding(vocab, width)
        g = torch.Generator().manual_seed(int(seed))
        q, _ = torch.linalg.qr(torch.randn(width, width, generator=g))
        self.W = nn.Parameter(q)
        self.c = nn.Parameter(torch.zeros(width, 8))
        self.head = nn.Linear(width, vocab)
        u = torch.zeros(width)
        u[0] = 1.0
        self.register_buffer("u", u)

    def forward(self, tokens):
        b, t = tokens.shape
        h = torch.zeros(b, self.width, device=tokens.device)
        logits, bits_out = [], []
        for step_tok in range(t):
            h = h + self.emb(tokens[:, step_tok])
            bit = torch.zeros(b, device=tokens.device)
            bits = []
            for _ in range(self.inner):
                z = h @ self.W.T + self.feedback * bit[:, None] * self.u[None, :]
                h = F.gelu(z)
                bit = (h[:, 12] - h[:, 13]) / math.sqrt(2.0)
                bits.append(bit)
            bits_out.append(torch.stack(bits, dim=1))
            logits.append(self.head(h))
        self.last_bits = torch.stack(bits_out, dim=1)
        return torch.stack(logits, dim=1)

    def params(self):
        return sum(p.numel() for p in self.parameters())


def train(data, steps, device, width, inner, lr, batch, seq, seed, feedback, spectral_rho=0.0):
    torch.manual_seed(seed)
    model = ARCStepLM(data["vocab"], width=width, inner_steps=inner, seed=seed, feedback=feedback).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = torch.Generator().manual_seed(seed + 1)
    for step in range(steps):
        x, y = batched(data["train"], batch, seq, rng, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if spectral_rho > 0:
            with torch.no_grad():
                sv = torch.linalg.svdvals(model.W)
                if float(sv[0]) > spectral_rho:
                    model.W.mul_(spectral_rho / sv[0])
        if (step + 1) % 500 == 0 or step == 0:
            print(f"fb={feedback} w={width} step {step + 1}/{steps} ce {float(loss):.4f}", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feedback", type=float, default=1.0)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--inner", type=int, default=10)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--spectral-rho", type=float, default=0.0)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_data()
    t0 = time.time()
    model = train(data, args.steps, device, args.width, args.inner, args.lr, args.batch, args.seq, args.seed, args.feedback, args.spectral_rho)
    va = evaluate(model, data["val"], args.batch, args.seq, device)
    te = evaluate(model, data["test"], args.batch, args.seq, device)
    tag = args.tag or f"stepLM_fb{args.feedback}_w{args.width}"
    rec = {"study": "arc_step_lm_v1", "tag": tag, "feedback": args.feedback, "width": args.width,
           "inner_steps": args.inner, "steps": args.steps, "seq": args.seq, "lr": args.lr, "seed": args.seed, "spectral_rho": args.spectral_rho,
           "params": model.params(), "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
           "wall_seconds": time.time() - t0, "device": str(device),
           "limits": "Derived architecture (learnable embedding and decoder; output feedback into intermediate states); one width, 2,000-step scale, single seed per arm; not Original ARC, not a frontier-model claim."}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
