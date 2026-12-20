"""ARC-LM v2: character-level LM with the full A2 adaptive correction.

The core is the ARC A2 method: dense self-connected W, synchronous updates
z = h @ W.T, h = phi0(z) + sum_k c[n,k] * B_k(z), where B_k are the anchored
cubic-spline basis functions and c the learned per-neuron coefficients. The
fixed scalar readout (h[12]-h[13])/sqrt(2) is kept as a probe. A linear
decoder maps the state to vocabulary logits.

The A2 forward is verified against the frozen NumPy kernel
``src.model_kernel_v1.forward`` before training (``--check-kernel``).
"""
from __future__ import annotations
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
AOS = REPO / "research" / "adaptive_self_organization"
sys.path.insert(0, str(AOS))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT))
from arc_lm_v1 import CKPT, RESULTS, TFTeacher, batched, bpc, evaluate, load_data, train_teacher  # noqa: E402
from src.model import BASIS_INDICES  # noqa: E402
from src.model_kernel_v1 import forward as kernel_forward  # noqa: E402

INV6 = 1.0 / 6.0


def phi0(z):
    q_lo = (1.0 + 0.8 * (-0.5 - z)).clamp_min(1e-6)
    q_hi = (1.0 + 4.0 * (z - 0.5)).clamp_min(1e-6)
    return torch.where(z < -0.5, -1.0 + 0.625 / q_lo,
                       torch.where(z > 0.5, 1.0 - 0.375 / q_hi, z + 0.5 * z * z))


def coeffs(c):
    """Local cubic coefficients C0..C3 [width,12] from anchored coefficients c [width,8]."""
    w = c.shape[0]
    a9 = torch.zeros(w, 9, dtype=c.dtype, device=c.device)
    for k, raw_index in enumerate(BASIS_INDICES):
        a9[:, raw_index] = c[:, k]
    a9[:, 4] = -0.25 * (c[:, 3] + c[:, 4])
    apad = torch.zeros(w, 15, dtype=c.dtype, device=c.device)
    apad[:, 3:12] = a9
    g0, g1, g2, g3 = apad[:, 0:12], apad[:, 1:13], apad[:, 2:14], apad[:, 3:15]
    return (
        (g0 + 4.0 * g1 + g2) * INV6,
        0.5 * (g2 - g0),
        0.5 * (g0 - 2.0 * g1 + g2),
        (-g0 + 3.0 * g1 - 3.0 * g2 + g3) * INV6,
    )


def correction(z, c):
    """Spline correction poly(z; c) with the kernel's exact index arithmetic."""
    width = c.shape[0]
    c0, c1, c2, c3 = coeffs(c)
    c0, c1, c2, c3 = c0.reshape(-1), c1.reshape(-1), c2.reshape(-1), c3.reshape(-1)
    base = (torch.arange(width, device=z.device) * 12 + 2)[None, :]
    u = 2.0 * z + 4.0
    uc = u.clamp(-2.0, 10.0)
    m = torch.clamp(torch.floor(uc), max=9.0)
    t = (uc - m).reshape(-1)
    qf = (m + base).long().reshape(-1)
    poly = ((c3[qf] * t + c2[qf]) * t + c1[qf]) * t + c0[qf]
    return poly.reshape(z.shape)


class ARCLM_A2(nn.Module):
    def __init__(self, vocab: int, width: int = 128, k_steps: int = 1, seed: int = 0):
        super().__init__()
        self.width, self.k_steps = int(width), int(k_steps)
        self.emb = nn.Embedding(vocab, width)
        g = torch.Generator().manual_seed(int(seed))
        q, _ = torch.linalg.qr(torch.randn(width, width, generator=g))
        self.W = nn.Parameter(q)
        self.c = nn.Parameter(torch.zeros(width, 8))
        self.head = nn.Linear(width, vocab)

    def forward(self, tokens):
        b, t = tokens.shape
        h = torch.zeros(b, self.width, device=tokens.device)
        logits, probes = [], []
        for step in range(t):
            h = h + self.emb(tokens[:, step])
            for _ in range(self.k_steps):
                z = h @ self.W.T
                h = phi0(z) + correction(z, self.c)
            logits.append(self.head(h))
            probes.append((h[:, 12] - h[:, 13]) / math.sqrt(2.0))
        self.last_probe = torch.stack(probes, dim=1)
        return torch.stack(logits, dim=1)

    def params(self):
        return sum(p.numel() for p in self.parameters())


def check_kernel(width=14, steps=6, batch=7, seed=0):
    """Compare the torch A2 core against the frozen NumPy kernel in FP64."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(batch, width))
    w = rng.normal(size=(width, width))
    c = 0.1 * rng.normal(size=(width, 8))
    ref = kernel_forward(x, w, c, steps, "A2")
    xt = torch.tensor(x, dtype=torch.float64)
    wt = torch.tensor(w, dtype=torch.float64)
    ct = torch.tensor(c, dtype=torch.float64)
    h = xt
    outs = []
    for _ in range(steps):
        z = h @ wt.T
        h = phi0(z) + correction(z, ct)
        outs.append((h[:, 12] - h[:, 13]) / math.sqrt(2.0))
    got = torch.stack(outs, dim=1).numpy()
    return float(np.max(np.abs(got - ref)))


def train_student_a2(data, teacher, steps, device, width, lr, batch, seq, seed, k_steps, kd):
    torch.manual_seed(seed)
    model = ARCLM_A2(data["vocab"], width=width, k_steps=k_steps, seed=seed).to(device)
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
            kl = F.kl_div(F.log_softmax(logits / T, dim=-1), F.softmax(t_logits / T, dim=-1), reduction="batchmean") * (T * T)
            loss = (1.0 - float(kd["alpha"])) * loss + float(kd["alpha"]) * kl
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 500 == 0 or step == 0:
            print(f"a2 w={width} kd={kd is not None} step {step + 1}/{steps} loss {float(loss):.4f}", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["student", "distill"], default="student")
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--k-steps", type=int, default=1)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--teacher", type=str, default="teacher_d128")
    ap.add_argument("--kd-alpha", type=float, default=0.1)
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--check-kernel", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.check_kernel:
        diff = check_kernel()
        print(json.dumps({"kernel_check_max_abs_diff_fp64": diff, "tolerance": 1e-12, "pass": bool(diff <= 1e-12)}, indent=2))
        return 0 if diff <= 1e-12 else 1
    torch.set_num_threads(4)
    data = load_data()
    CKPT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    teacher = None
    kd = None
    if args.mode == "distill":
        teacher = TFTeacher(data["vocab"]).to(device)
        teacher.load_state_dict(torch.load(CKPT / f"{args.teacher}.pt", map_location=device))
        teacher.eval()
        kd = {"temperature": args.kd_temp, "alpha": args.kd_alpha}
    model = train_student_a2(data, teacher, args.steps, device, args.width, args.lr, args.batch, args.seq, args.seed, args.k_steps, kd)
    va = evaluate(model, data["val"], args.batch, args.seq, device)
    te = evaluate(model, data["test"], args.batch, args.seq, device)
    tag = args.tag or f"arcA2_w{args.width}_{args.mode}"
    torch.save(model.state_dict(), CKPT / f"{tag}.pt")
    rec = {"mode": args.mode, "core": "A2", "tag": tag, "width": args.width, "k_steps": args.k_steps,
           "params": model.params(), "steps": args.steps, "lr": args.lr, "kd": kd,
           "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
           "wall_seconds": time.time() - t0, "device": str(device)}
    (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
