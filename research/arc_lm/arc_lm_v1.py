"""ARC-LM v1: character-level language model on the ARC fixed-state dense recurrence.

Core (ARC method): a dense self-connected state matrix W, synchronous updates
h <- act(h @ W.T) with one-shot input injection per token, and the fixed scalar
readout (h[12]-h[13])/sqrt(2) kept as a probe output. A linear decoder maps the
state to vocabulary logits (the decoder is not part of the ARC readout).

Modes:
  teacher   small causal Transformer trained with cross-entropy
  student   ARC-LM trained with cross-entropy
  distill   ARC-LM trained with CE + soft-target KD from the teacher logits
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "tinyshakespeare.txt"
CKPT = ROOT / "checkpoints"
RESULTS = ROOT / "results"


def load_data(val_frac=0.05, test_frac=0.05):
    text = DATA.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    ids = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    n = len(ids)
    n_test, n_val = int(n * test_frac), int(n * val_frac)
    return {
        "train": ids[: n - n_val - n_test],
        "val": ids[n - n_val - n_test : n - n_test],
        "test": ids[n - n_test :],
        "vocab": len(chars),
        "stoi": stoi,
    }


def batched(ids, batch, seq, rng, device):
    ix = torch.randint(len(ids) - seq - 1, (batch,), generator=rng)
    x = torch.stack([ids[i : i + seq] for i in ix]).to(device)
    y = torch.stack([ids[i + 1 : i + seq + 1] for i in ix]).to(device)
    return x, y


def bpc(ce: float) -> float:
    return float(ce / math.log(2.0))


class ARCLM(nn.Module):
    """ARC fixed-state dense recurrence as a causal sequence model."""

    def __init__(self, vocab: int, width: int = 128, k_steps: int = 1, seed: int = 0):
        super().__init__()
        self.width, self.k_steps = int(width), int(k_steps)
        self.emb = nn.Embedding(vocab, width)
        g = torch.Generator().manual_seed(int(seed))
        q, _ = torch.linalg.qr(torch.randn(width, width, generator=g))
        self.W = nn.Parameter(q)
        self.head = nn.Linear(width, vocab)

    def forward(self, tokens):
        b, t = tokens.shape
        h = torch.zeros(b, self.width, device=tokens.device)
        logits, probes = [], []
        for step in range(t):
            h = h + self.emb(tokens[:, step])          # one-shot token input into the state
            for _ in range(self.k_steps):
                h = F.gelu(h @ self.W.T)               # synchronous dense ARC update
            logits.append(self.head(h))
            probes.append((h[:, 12] - h[:, 13]) / math.sqrt(2.0))  # fixed ARC readout (probe)
        self.last_probe = torch.stack(probes, dim=1) if self.width > 13 else None
        return torch.stack(logits, dim=1)

    def params(self):
        return sum(p.numel() for p in self.parameters())


class TFTeacher(nn.Module):
    def __init__(self, vocab: int, d: int = 128, heads: int = 4, layers: int = 2, ff: int = 256, ctx: int = 256):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, tokens):
        t = tokens.shape[1]
        x = self.tok(tokens) + self.pos(torch.arange(t, device=tokens.device))[None]
        mask = torch.triu(torch.ones(t, t, device=tokens.device, dtype=torch.bool), diagonal=1)
        x = self.blocks(x, mask=mask)
        return self.head(self.ln(x))

    def params(self):
        return sum(p.numel() for p in self.parameters())


@torch.no_grad()
def evaluate(model, ids, batch, seq, device, batches=32, seed=1234):
    model.eval()
    rng = torch.Generator().manual_seed(seed)
    total, n = 0.0, 0
    for _ in range(batches):
        x, y = batched(ids, batch, seq, rng, device)
        logits = model(x)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        total += float(ce) * y.numel()
        n += y.numel()
    model.train()
    return total / n


def train_teacher(data, steps, device, lr=3e-4, batch=64, seq=128, seed=0, ctx=256):
    torch.manual_seed(seed)
    model = TFTeacher(data["vocab"], ctx=ctx).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = torch.Generator().manual_seed(seed + 1)
    for step in range(steps):
        x, y = batched(data["train"], batch, seq, rng, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 500 == 0 or step == 0:
            print(f"teacher step {step + 1}/{steps} ce {float(loss):.4f}", flush=True)
    return model


def train_student(data, teacher, steps, device, width, lr=3e-3, batch=32, seq=128, seed=0, k_steps=1, kd=None):
    torch.manual_seed(seed)
    model = ARCLM(data["vocab"], width=width, k_steps=k_steps, seed=seed).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = torch.Generator().manual_seed(seed + 1)
    for step in range(steps):
        x, y = batched(data["train"], batch, seq, rng, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        if kd is not None:
            with torch.no_grad():
                t_logits = teacher(x)
            T = float(kd["temperature"])
            kl = F.kl_div(
                F.log_softmax(logits / T, dim=-1),
                F.softmax(t_logits / T, dim=-1),
                reduction="batchmean",
            ) * (T * T)
            loss = (1.0 - float(kd["alpha"])) * loss + float(kd["alpha"]) * kl
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 500 == 0 or step == 0:
            print(f"student w={width} kd={kd is not None} step {step + 1}/{steps} loss {float(loss):.4f}", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["teacher", "student", "distill"], required=True)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--k-steps", type=int, default=1)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--teacher", type=str, default="")
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--kd-alpha", type=float, default=0.5)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_data()
    print(f"data chars train={len(data['train'])} val={len(data['val'])} test={len(data['test'])} vocab={data['vocab']} device={device}", flush=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if args.mode == "teacher":
        model = train_teacher(data, args.steps, device, lr=args.lr, batch=args.batch, seq=args.seq, seed=args.seed)
        va = evaluate(model, data["val"], args.batch, args.seq, device)
        te = evaluate(model, data["test"], args.batch, args.seq, device)
        tag = args.tag or "teacher"
        torch.save(model.state_dict(), CKPT / f"{tag}.pt")
        rec = {"mode": "teacher", "tag": tag, "params": model.params(), "steps": args.steps,
               "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
               "wall_seconds": time.time() - t0, "device": str(device)}
    else:
        teacher = None
        if args.mode == "distill":
            teacher = TFTeacher(data["vocab"]).to(device)
            teacher.load_state_dict(torch.load(CKPT / f"{args.teacher}.pt", map_location=device))
            teacher.eval()
        kd = {"temperature": args.kd_temp, "alpha": args.kd_alpha} if args.mode == "distill" else None
        model = train_student(data, teacher, args.steps, device, args.width, lr=args.lr, batch=args.batch, seq=args.seq, seed=args.seed, k_steps=args.k_steps, kd=kd)
        va = evaluate(model, data["val"], args.batch, args.seq, device)
        te = evaluate(model, data["test"], args.batch, args.seq, device)
        tag = args.tag or f"arc_w{args.width}_k{args.k_steps}_{args.mode}"
        torch.save(model.state_dict(), CKPT / f"{tag}.pt")
        rec = {"mode": args.mode, "tag": tag, "width": args.width, "k_steps": args.k_steps,
               "params": model.params(), "steps": args.steps, "kd": kd,
               "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
               "wall_seconds": time.time() - t0, "device": str(device)}
    (RESULTS / f"{rec['tag']}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
