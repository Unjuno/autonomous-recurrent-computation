"""Item 05: function extraction via neuron ablation on a saved compliant ARC model.

Loads checkpoints/compliant_w.npz (W, c saved by an arc_lang_compliant_v8 run),
recomputes the validation inputs exactly as the compliant runner does, and
measures the NMSE increase under single-neuron ablation at every step.
Reports the normalized importance profile, effective neuron count (entropy),
top neurons and how much of the importance the top 10 carry. No training.
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
AOS = REPO / "research" / "adaptive_self_organization"
sys.path.insert(0, str(AOS)); sys.path.insert(0, str(ROOT))
import arc_lang_compliant_v8 as V  # noqa: E402

STEPS = 10


def coeffs(c):
    n = c.shape[0]
    a9 = np.zeros((n, 9))
    for k, ri in enumerate(V.BASIS_INDICES):
        a9[:, ri] = c[:, k]
    a9[:, 4] = -0.25 * (c[:, 3] + c[:, 4])
    apad = np.zeros((n, 15)); apad[:, 3:12] = a9
    g0, g1, g2, g3 = apad[:, 0:12], apad[:, 1:13], apad[:, 2:14], apad[:, 3:15]
    return ((g0 + 4 * g1 + g2) / 6, (g2 - g0) / 2, (g0 - 2 * g1 + g2) / 2, (-g0 + 3 * g1 - 3 * g2 + g3) / 6)


def forward(x, w, c, ablate=None):
    c0, c1, c2, c3 = coeffs(c)
    n = w.shape[0]
    base = (np.arange(n) * 12 + 2)[None, :]
    h = x.copy()
    outs = []
    for _ in range(STEPS):
        z = h @ w.T
        uc = np.clip(2 * z + 4, -2, 10)
        m = np.minimum(np.floor(uc), 9)
        qf = (m + base).astype(np.intp).reshape(-1)
        tt = (uc - m).reshape(-1)
        poly = ((c3.reshape(-1)[qf] * tt + c2.reshape(-1)[qf]) * tt + c1.reshape(-1)[qf]) * tt + c0.reshape(-1)[qf]
        h = V._phi0(z) + poly.reshape(z.shape)
        if ablate is not None:
            h[:, ablate] = 0.0
        outs.append((h[:, 12] - h[:, 13]) / math.sqrt(2))
    return np.stack(outs, 1)


def main():
    text = (ROOT / "data" / "tinyshakespeare.txt").read_text(encoding="utf-8")
    chars = sorted(set(text)); stoi = {ch: i for i, ch in enumerate(chars)}; vocab = len(chars)
    ids = np.array([stoi[ch] for ch in text], dtype=np.int64)
    n = len(ids); n_te = int(n * 0.05); n_va = int(n * 0.05)
    tr = ids[: n - n_va - n_te]; va = ids[n - n_va - n_te : n - n_te]

    def pairs(seq):
        pos = np.arange(len(seq) - 1)
        x = np.zeros((len(pos), vocab * 2))
        for j in range(2):
            shift = 1 - j
            tok = np.where(pos - shift >= 0, seq[np.maximum(pos - shift, 0)], 0)
            x[pos, j * vocab + tok] = 1.0
        return x, seq[1:]

    xtr, ytr = pairs(tr)
    xva, yva = pairs(va)
    freq = np.bincount(tr, minlength=vocab).astype(np.float64)
    V.N_BITS = STEPS
    code = V.codes(vocab, "maxmin", freq)
    z = np.load(ROOT / "checkpoints" / "compliant_w.npz")
    w, c = z["w"], z["c"]
    width = w.shape[0]
    inv = 1.0 / np.var(code[ytr], axis=0)
    target = code[yva]

    def nmse(pred):
        r = pred - target
        return float(np.mean(np.mean(r * r, axis=0) * inv))

    base = nmse(forward(xva, w, c))
    D = np.empty(width)
    for j in range(width):
        D[j] = nmse(forward(xva, w, c, ablate=j)) - base
    Dp = np.maximum(D, 0.0)
    s = float(Dp.sum())
    prof = Dp / s if s > 0 else Dp
    nz = prof[prof > 0]
    ent = float(np.exp(-(nz * np.log(nz)).sum())) if len(nz) else 0.0
    top = [int(i) for i in np.argsort(-Dp)[:10]]
    rec = {
        "study": "item05_ablation", "checkpoint": "checkpoints/compliant_w.npz",
        "width": int(width), "steps": STEPS, "params": int(w.size + c.size),
        "base_nmse_val": base,
        "effective_neurons": ent,
        "top_neurons": top,
        "top10_importance_frac": float(prof[top].sum()),
        "mean_abs_delta": float(np.mean(np.abs(D))),
        "per_neuron_delta": [float(v) for v in D],
        "limits": "Original ARC math only; one saved checkpoint (from a reach seed-2 run); the compliant bit-code interface uses a shared validation input (task identity enters through data seeds, not a task channel); single-neuron ablation proxy, not circuit identification.",
    }
    (ROOT / "results" / "item05_ablation.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("base_nmse_val", "effective_neurons", "top_neurons", "top10_importance_frac", "mean_abs_delta")}, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
