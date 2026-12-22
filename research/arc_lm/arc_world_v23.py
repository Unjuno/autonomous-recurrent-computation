"""Compliant Original-ARC time-series model v3: next-bin prediction on a chaotic Lorenz series.

Original ARC only (dense shared W, synchronous updates, one-shot fixed input,
A2 activation with learned c, fixed scalar readout, no learnable input/output
layer, no attention/gates/router/injection).

Fixed interface: the x coordinate of the Lorenz system is quantized into 65
equal-frequency bins; input = one-hot of the last 4 bins (260 dims); the fixed
scalar readout is read at 10 distinct times, each carrying one bit of a fixed
max-min-Hamming binary code of the next bin. Decoding is nearest code.
"""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
AOS = REPO / "research" / "adaptive_self_organization"
sys.path.insert(0, str(AOS))
from src.model_kernel_v1 import loss_grad as kernel_loss_grad, forward as kernel_forward  # noqa: E402

RESULTS = ROOT / "results"
VOCAB, BITS = 65, 10
CTX = int(sys.argv[1]) if len(sys.argv) > 1 else 8
WIDTH = VOCAB * CTX
BUDGET, BATCH = 2000, 32
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0


def lorenz(n=60000, dt=0.01, seed=3):
    rng = np.random.default_rng(seed)
    s = np.array([1.0 + 0.01 * rng.normal(), 1.0, 20.0])
    xs = np.empty(n)
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0

    def f(v):
        return np.array([sigma * (v[1] - v[0]), v[0] * (rho - v[2]) - v[1], v[0] * v[1] - beta * v[2]])

    for i in range(n):
        k1 = f(s); k2 = f(s + 0.5 * dt * k1); k3 = f(s + 0.5 * dt * k2); k4 = f(s + dt * k3)
        s = s + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        xs[i] = s[0]
    return xs


def quantize(xs, vocab=VOCAB):
    edges = np.quantile(xs, np.linspace(0, 1, vocab + 1)[1:-1])
    return np.searchsorted(edges, xs)


def maxmin_code(vocab, freq, bits=BITS):
    all_codes = np.array([[((v >> k) & 1) for k in range(bits)] for v in range(2 ** bits)], dtype=np.float64)
    assigned, taken = {}, set()
    for tok in np.argsort(-freq, kind="stable"):
        if not assigned:
            pick = 0
        else:
            used = np.array([all_codes[i] for i in assigned.values()])
            best, best_d = None, -1
            for i in range(len(all_codes)):
                if i in taken:
                    continue
                d = int(np.min(np.sum(np.abs(all_codes[i][None] - used), axis=1)))
                if d > best_d:
                    best, best_d = i, d
            pick = best
        assigned[int(tok)] = pick
        taken.add(pick)
    out = np.zeros((vocab, bits))
    for tok, i in assigned.items():
        out[tok] = all_codes[i]
    return 2.0 * out - 1.0


def make_pairs(bins, vocab, ctx):
    pos = np.arange(len(bins) - 1)
    x = np.zeros((len(pos), vocab * ctx))
    for j in range(ctx):
        shift = ctx - 1 - j
        tok = np.where(pos - shift >= 0, bins[np.maximum(pos - shift, 0)], 0)
        x[pos, j * vocab + tok] = 1.0
    return x, bins[1:]


class Adam:
    def __init__(self, lr=1e-3):
        self.lr, self.t, self.m, self.v = lr, 0, {}, {}

    def step(self, params, grads):
        self.t += 1
        for name, g in grads.items():
            m = self.m.get(name, np.zeros_like(g)); v = self.v.get(name, np.zeros_like(g))
            m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
            self.m[name], self.v[name] = m, v
            params[name] -= self.lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)


def initial_w(n, seed):
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    return q * np.where(np.diag(r) >= 0, 1.0, -1.0)


def main():
    bins = quantize(lorenz())
    n_te = 5000
    tr, va, te = bins[:-2 * n_te - 1], bins[-2 * n_te - 1:-n_te - 1], bins[-n_te - 1:]
    freq = np.bincount(tr, minlength=VOCAB).astype(np.float64)
    code = maxmin_code(VOCAB, freq)
    xtr, ytr = make_pairs(tr, VOCAB, CTX)
    xva, yva = make_pairs(va, VOCAB, CTX)
    xte, yte = make_pairs(te, VOCAB, CTX)
    times, invvar = np.arange(BITS), np.ones(BITS)
    params = {"w": initial_w(WIDTH, SEED), "c": np.zeros((WIDTH, 8))}
    opt = Adam(1e-3)
    rng = np.random.default_rng(SEED + 1)
    t0 = time.time()
    for step in range(BUDGET):
        idx = rng.integers(0, len(xtr), BATCH)
        bits = code[ytr[idx]]
        pred = kernel_forward(xtr[idx], params["w"], params["c"], BITS, "A2")
        d2 = ((pred[:, None, :] - code[None, :, :]) ** 2).sum(-1)
        logits = -d2 / (2 * 0.5)
        logits -= logits.max(axis=1, keepdims=True)
        logp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
        onehot = np.zeros_like(logp); onehot[np.arange(len(idx)), ytr[idx]] = 1.0
        dpred = ((onehot - np.exp(logp))[:, None, :] * (pred[:, :, None] - code.T[None, :, :])).sum(-1) / (len(idx) * 0.5)
        y_eff = pred - dpred * (len(idx) * BITS) / 2.0
        loss, gw, gc = kernel_loss_grad(xtr[idx], y_eff, params["w"], params["c"], BITS, times, invvar, "A2", compute_grad_c=True)
        if not math.isfinite(float(loss)):
            raise FloatingPointError("non-finite loss")
        gnorm = math.sqrt(float((gw * gw).sum() + (gc * gc).sum()))
        sc = min(1.0, 1.0 / max(gnorm, 1e-12))
        opt.step(params, {"w": gw * sc, "c": gc * sc})
        if (step + 1) % 500 == 0 or step == 0:
            print(f"step {step + 1}/{BUDGET} kernel_mse {float(loss):.4f}", flush=True)

    def metrics(x, y):
        pred = kernel_forward(x, params["w"], params["c"], BITS, "A2")
        d2 = ((pred[:, None, :] - code[None, :, :]) ** 2).sum(-1)
        tok = np.argmin(d2, axis=1)
        logits = -d2 / (2 * 0.5); logits -= logits.max(axis=1, keepdims=True)
        logp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
        bpc = float(-np.mean(logp[np.arange(len(y)), y]) / math.log(2.0))
        return {"token_acc": float(np.mean(tok == y)), "bpc_sigma2_0.5": bpc}

    vm, tm = metrics(xva, yva), metrics(xte, yte)
    cur = np.array([np.argmax(xva[i, (CTX - 1) * VOCAB:(CTX) * VOCAB]) for i in range(len(xva))])
    persist = float(np.mean(cur == yva))
    uni = float(np.mean(yva == np.argmax(freq)))
    rec = {
        "study": "arc_world_v23", "kind": "original_ARC_only_chaotic_series",
        "series": "Lorenz x, 65 equal-frequency bins, dt .01, 60,000 steps",
        "width": WIDTH, "context": CTX, "bits": BITS, "steps_budget": BUDGET, "seed": SEED,
        "params": int(WIDTH * WIDTH + WIDTH * 8),
        "val": vm, "test": tm,
        "persistence_test_acc": persist, "unigram_test_acc": uni,
        "beats_persistence": bool(tm["token_acc"] > persist),
        "beats_unigram": bool(tm["token_acc"] > uni),
        "wall_seconds": time.time() - t0,
        "limits": "Original ARC only; chaotic Lorenz series binned to 65 symbols, 4-symbol fixed context, 10-bit max-min code readout, NLL objective via equivalent target, W+c only, 2,000 steps, single seed; tiny proxy only.",
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"arc_world_v23_ctx{CTX}_s{SEED}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("val", "test", "persistence_test_acc", "unigram_test_acc", "params")}, indent=2), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
