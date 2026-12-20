"""Compliant Original-ARC language experiment v8 (controllability/reachability study).

Uses the Original ARC exactly as frozen in ``src.model_kernel_v1``:
one dense W shared over all steps, synchronous updates, one-shot fixed
input, original activation (A2: phi0 + learned anchored spline c), fixed
scalar readout (h[12]-h[13])/sqrt(2), no learnable input/output layer, no
bias, no attention, no gates, no router, no injection into intermediate
states.

Language interface (analysis-side, not a learned layer):
- fixed input code: one-hot of the current token (bigram) or the
  concatenation of the one-hots of (previous, current) tokens (context 2);
- fixed 7-bit binary code of each token as the target;
- the fixed scalar readout is read at 7 distinct times; each scalar is
  trained (MSE) toward one bit of the NEXT token's code;
- decoding is nearest-code in bit space (Hamming/Euclidean), a fixed
  analysis rule, not a learned head.

Only W and c are learned (Adam, gradient clipping, minibatch).
"""
from __future__ import annotations
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
AOS = REPO / "research" / "adaptive_self_organization"
sys.path.insert(0, str(AOS))
from src.model_kernel_v1 import forward as kernel_forward, loss_grad as kernel_loss_grad  # noqa: E402
from src.model import BASIS_INDICES  # noqa: E402

DATA = ROOT / "data" / "tinyshakespeare.txt"
RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints"
N_BITS = 7


def load_ids():
    text = DATA.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    ids = np.array([stoi[ch] for ch in text], dtype=np.int64)
    n = len(ids)
    n_te = int(n * 0.05)
    n_va = int(n * 0.05)
    return {"train": ids[: n - n_va - n_te], "val": ids[n - n_va - n_te : n - n_te], "test": ids[n - n_te :], "vocab": len(chars)}


def gray_bits(v):
    g = v ^ (v >> 1)
    return ((g[:, None] >> np.arange(N_BITS)[None, :]) & 1).astype(np.float64)


def maxmin_bits(vocab, freq):
    """Greedy max-min-Hamming codebook over N_BITS bits, tokens ordered by frequency."""
    order = np.argsort(-freq, kind="stable")
    all_codes = np.array([[((v >> k) & 1) for k in range(N_BITS)] for v in range(2 ** N_BITS)], dtype=np.float64)
    assigned = {}
    taken = set()
    for tok in order:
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
    out = np.zeros((vocab, N_BITS), dtype=np.float64)
    for tok, i in assigned.items():
        out[tok] = all_codes[i]
    return out


def codes(vocab, scheme="binary", freq=None):
    v = np.arange(vocab)
    if scheme == "binary":
        bits = ((v[:, None] >> np.arange(N_BITS)[None, :]) & 1).astype(np.float64)
    elif scheme == "gray":
        bits = gray_bits(v)
    elif scheme == "maxmin":
        assert freq is not None
        bits = maxmin_bits(vocab, freq)
    else:
        raise ValueError(scheme)
    return 2.0 * bits - 1.0  # {-1,+1}


def make_pairs(ids, vocab, context):
    prev = np.concatenate([[0], ids[:-2]]) if context >= 2 else None
    cur = ids[:-1]
    nxt = ids[1:]
    x = np.zeros((len(cur), vocab * context), dtype=np.float64)
    if context == 1:
        x[np.arange(len(cur)), cur] = 1.0
    else:
        x[np.arange(len(cur)), prev] = 1.0
        x[np.arange(len(cur)), vocab + cur] = 1.0
    return x, nxt


def initial_w(n, seed):
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    return q * np.where(np.diag(r) >= 0, 1.0, -1.0)


class Adam:
    def __init__(self, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = {}
        self.v = {}

    def step(self, params, grads):
        self.t += 1
        for name, g in grads.items():
            m = self.m.get(name, np.zeros_like(g))
            v = self.v.get(name, np.zeros_like(g))
            m = self.b1 * m + (1 - self.b1) * g
            v = self.b2 * v + (1 - self.b2) * g * g
            self.m[name], self.v[name] = m, v
            params[name] -= self.lr * (m / (1 - self.b1 ** self.t)) / (np.sqrt(v / (1 - self.b2 ** self.t)) + self.eps)


def predict_bits(x, w, c, steps):
    """Forward the frozen kernel (readout only) by calling it once per active time."""
    from src.model_kernel_v1 import forward as kernel_forward
    out = kernel_forward(x, w, c, steps, "A2")
    return out  # [batch, steps] fixed scalar readouts at each time


def _phi0(z):
    q_lo = np.maximum(1.0 + 0.8 * (-0.5 - z), 1e-6)
    q_hi = np.maximum(1.0 + 4.0 * (z - 0.5), 1e-6)
    return np.where(z < -0.5, -1.0 + 0.625 / q_lo, np.where(z > 0.5, 1.0 - 0.375 / q_hi, z + 0.5 * z * z))


def reachability(w, c, x0, steps):
    """Linearized reachable-set metrics from the fixed input state.

    P_t = J_{t-1}...J_0 with J = diag(phi0'(z)+corr'(z)) W along the nominal
    trajectory; readout vector c_read = (e12-e13)/sqrt2.
    """
    n = w.shape[0]
    c_read = np.zeros(n)
    c_read[12], c_read[13] = 1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0)
    h = np.array(x0, dtype=np.float64)
    P = np.eye(n)
    out = []
    a9 = np.zeros((n, 9))
    for k, raw_index in enumerate(BASIS_INDICES):
        a9[:, raw_index] = c[:, k]
    a9[:, 4] = -0.25 * (c[:, 3] + c[:, 4])
    apad = np.zeros((n, 15))
    apad[:, 3:12] = a9
    g0, g1, g2, g3 = apad[:, 0:12], apad[:, 1:13], apad[:, 2:14], apad[:, 3:15]
    c0 = (g0 + 4.0 * g1 + g2) / 6.0
    c1 = 0.5 * (g2 - g0)
    c2 = 0.5 * (g0 - 2.0 * g1 + g2)
    c3 = (-g0 + 3.0 * g1 - 3.0 * g2 + g3) / 6.0
    base = (np.arange(n) * 12 + 2)[None, :]
    for t in range(steps):
        z = h @ w.T
        u = 2.0 * z + 4.0
        uc = np.clip(u, -2.0, 10.0)
        m = np.minimum(np.floor(uc), 9.0)
        qf = (m + base).astype(np.intp).reshape(-1)
        tt = (uc - m).reshape(-1)
        p3, p2, p1, p0 = c3.reshape(-1)[qf], c2.reshape(-1)[qf], c1.reshape(-1)[qf], c0.reshape(-1)[qf]
        dcorr = 2.0 * (3.0 * p3 * tt * tt + 2.0 * p2 * tt + p1)
        q_lo = np.maximum(1.0 + 0.8 * (-0.5 - z), 1e-6)
        q_hi = np.maximum(1.0 + 4.0 * (z - 0.5), 1e-6)
        dphi = np.where(z < -0.5, 0.5 / (q_lo * q_lo), np.where(z > 0.5, 1.5 / (q_hi * q_hi), 1.0 + z))
        d = (dphi + dcorr).reshape(1, -1)
        J = d * w
        P = J @ P
        sv = np.linalg.svd(P, compute_uv=False)
        pp = sv * sv / max(float((sv * sv).sum()), 1e-300)
        nz = pp[pp > 0]
        out.append({
            "time": t,
            "readout_reach": float(np.sum((P.T @ c_read) ** 2)),
            "max_singular": float(sv[0]), "min_singular": float(sv[-1]),
            "effective_rank": float(np.exp(-(nz * np.log(nz)).sum())),
            "stable_rank": float((sv * sv).sum() / (sv[0] ** 2)) if sv[0] > 0 else 0.0,
        })
        poly = ((p3 * tt + p2) * tt + p1) * tt + p0
        h = _phi0(z) + poly.reshape(z.shape)
    return out


def evaluate(x, nxt, w, c, code, steps, sigma2=0.5):
    pred = predict_bits(x, w, c, steps)
    target = code[nxt]
    bit_mse = float(np.mean((pred - target) ** 2))
    bit_acc = float(np.mean(np.sign(pred) == target))
    bit_acc_per_bit = [float(v) for v in np.mean(np.sign(pred) == target, axis=0)]
    d2 = ((pred[:, None, :] - code[None, :, :]) ** 2).sum(-1)
    tok = np.argmin(d2, axis=1)
    tok_acc = float(np.mean(tok == nxt))
    logp = -d2 / (2 * sigma2)
    logp = logp - logp.max(axis=1, keepdims=True)
    logp = logp - np.log(np.exp(logp).sum(axis=1, keepdims=True))
    bpc = float(-np.mean(logp[np.arange(len(nxt)), nxt]) / math.log(2.0))
    return {"bit_mse": bit_mse, "bit_acc": bit_acc, "bit_acc_per_bit": bit_acc_per_bit, "token_acc": tok_acc, "bpc_sigma2_0.5": bpc}


def unigram_bpc(ids_train, ids_eval, vocab):
    counts = np.bincount(ids_train, minlength=vocab).astype(np.float64)
    p = (counts + 1.0) / (counts.sum() + vocab)
    return float(-np.mean(np.log2(p[ids_eval])))


def main():
    global N_BITS
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", type=int, default=1, choices=[1, 2])
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--horizon", type=int, default=N_BITS)
    ap.add_argument("--code", type=str, default="binary", choices=["binary", "gray", "maxmin"])
    ap.add_argument("--bits", type=int, default=N_BITS)
    ap.add_argument("--time-order", type=str, default="natural", choices=["natural", "reversed", "freq"])
    ap.add_argument("--objective", type=str, default="mse", choices=["mse", "nll"])
    ap.add_argument("--sigma2", type=float, default=0.5)
    ap.add_argument("--c-l2", type=float, default=0.0)
    ap.add_argument("--c-l1", type=float, default=0.0)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()

    N_BITS = int(args.bits)
    d = load_ids()
    vocab = d["vocab"]
    freq = np.bincount(d["train"], minlength=vocab).astype(np.float64)
    code = codes(vocab, args.code, freq)
    if args.time_order == "reversed":
        perm = np.arange(N_BITS)[::-1]
    elif args.time_order == "freq":
        p1 = np.asarray(freq[None, :] @ (code > 0).astype(np.float64)).ravel() / freq.sum()
        p1 = np.clip(p1, 1e-12, 1.0 - 1e-12)
        ent = -(p1 * np.log2(p1) + (1.0 - p1) * np.log2(1.0 - p1))
        perm = np.argsort(-ent, kind="stable")
    else:
        perm = np.arange(N_BITS)
    code = code[:, perm]
    xtr, ytr = make_pairs(d["train"], vocab, args.context)
    xva, yva = make_pairs(d["val"], vocab, args.context)
    xte, yte = make_pairs(d["test"], vocab, args.context)
    n = xtr.shape[1]
    steps = max(int(args.horizon), N_BITS)  # one distinct readout time per output bit
    times = np.arange(steps)
    invvar = np.ones(steps, dtype=np.float64)

    w = initial_w(n, args.seed)
    c = np.zeros((n, 8), dtype=np.float64)
    params = {"w": w, "c": c}
    opt = Adam(lr=args.lr)
    rng = np.random.default_rng(args.seed + 1)
    t0 = time.time()
    for step in range(args.steps):
        idx = rng.integers(0, len(xtr), args.batch)
        y = code[ytr[idx]]
        if args.objective == "nll":
            pred = kernel_forward(xtr[idx], params["w"], params["c"], steps, "A2")
            d2 = ((pred[:, None, :] - code[None, :, :]) ** 2).sum(-1)
            logits = -d2 / (2.0 * args.sigma2)
            logits = logits - logits.max(axis=1, keepdims=True)
            logp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
            onehot = np.zeros_like(logp)
            onehot[np.arange(len(idx)), ytr[idx]] = 1.0
            nll = float(-np.mean(logp[np.arange(len(idx)), ytr[idx]]))
            dpred = ((onehot - np.exp(logp))[:, None, :] * (pred[:, :, None] - code.T[None, :, :])).sum(-1) / (len(idx) * args.sigma2)
            y = pred - dpred * (len(idx) * steps) / 2.0
        loss, gw, gc = kernel_loss_grad(xtr[idx], y, params["w"], params["c"], steps, times, invvar, "A2", compute_grad_c=True)
        if not math.isfinite(float(loss)):
            raise FloatingPointError("non-finite loss")
        gnorm = math.sqrt(float((gw * gw).sum() + (gc * gc).sum()))
        sc = min(1.0, 1.0 / max(gnorm, 1e-12))
        opt.step(params, {"w": gw * sc, "c": gc * sc})
        if args.c_l2:
            params["c"] -= args.lr * args.c_l2 * params["c"]
        if args.c_l1:
            params["c"] -= args.lr * args.c_l1 * np.sign(params["c"])
        if (step + 1) % 500 == 0 or step == 0:
            print(f"ctx={args.context} step {step + 1}/{args.steps} mse {float(loss):.4f}", flush=True)

    sv = np.linalg.svd(params["w"], compute_uv=False)
    pp = sv * sv / max(float((sv * sv).sum()), 1e-300)
    nz = pp[pp > 0]
    spectrum = {
        "singular_values": [float(v) for v in sv],
        "spectral_norm": float(sv[0]), "min_singular": float(sv[-1]),
        "condition_number": float(sv[0] / max(float(sv[-1]), 1e-300)),
        "effective_rank": float(np.exp(-(nz * np.log(nz)).sum())),
        "stable_rank": float((sv * sv).sum() / (sv[0] ** 2)),
        "frobenius": float(np.sqrt((sv * sv).sum())),
    }
    x0 = xva.mean(axis=0)
    CKPT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CKPT / f"compliant_w.npz", w=params["w"], c=params["c"])
    reach = reachability(params["w"], params["c"], x0, steps)
    rec = {
        "study": "arc_lang_compliant_v1", "kind": "original_ARC_only", "spectrum": spectrum, "reachability": reach,
        "context": args.context, "code_scheme": args.code, "n_bits": N_BITS, "time_order": args.time_order, "objective": args.objective, "sigma2": args.sigma2, "c_l2": args.c_l2, "c_l1": args.c_l1, "bit_permutation": [int(i) for i in perm], "vocab": vocab, "input_dim": n,
        "params": int(n * n + n * 8), "steps_budget": args.steps, "lr": args.lr, "seed": args.seed,
        "arc_steps": steps, "active_times": times.tolist(),
        "val": evaluate(xva, yva, params["w"], params["c"], code, steps),
        "test": evaluate(xte, yte, params["w"], params["c"], code, steps),
        "unigram_val_bpc": unigram_bpc(d["train"], d["val"], vocab),
        "wall_seconds": time.time() - t0,
        "limits": "Original ARC only (no learnable input/output layer, no attention/gates/router, no injection); fixed one-hot input code, fixed 7-bit output code, nearest-code decoding is analysis-side; tiny Shakespeare char-level; single seed; small W.",
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"arc_compliant_ctx{args.context}"
    (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
