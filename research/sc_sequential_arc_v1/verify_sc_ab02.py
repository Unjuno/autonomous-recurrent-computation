"""SC-AB02 correctness control: prefix split equivalence for fixed-W/B ARC transition.

Derived sequential interface (separate from one-shot Original ARC):
  primary:     G_x(h) = phi(h W^T + x B^T)
  alt control: G_x(h) = phi((h + x B^T) W^T)   [pre-state injection]
Fixed deterministic W, B (N=20, token vocab=6), fixed h0=0, fixed analysis
projection R (6xN); no dropout, no learned modules. Tests every split point of
>=100 sequences including empty/full prefix, repeated tokens, explicit
[1,2,3,4]+[5,6], batch independence, boundary serialization, NumPy vs PyTorch
backend, FP64 and FP32 tolerances. This is a correctness test, not accuracy.
"""
from __future__ import annotations
import json
import math
import sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "arc_language_scale_v1"))
from arc.core import activation as np_activation  # noqa: E402
from arc_core_torch import phi_torch  # noqa: E402

N = 20
V = 7  # tokens 0..6; explicit [1,2,3,4]+[5,6] uses 1..6
LMAX = 8
FP64_TOL = 1e-12
FP32_TOL = 1e-4


def build_params(seed=20261231):
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(N, N)) / math.sqrt(N)
    # modest spectral radius to keep state bounded over test horizon
    W = W / (np.linalg.svd(W, compute_uv=False)[0] / 0.9)
    B = rng.normal(size=(V, N)) / math.sqrt(N)
    R = rng.normal(size=(V, N)) / math.sqrt(N)
    h0 = np.zeros(N, dtype=np.float64)
    return W.astype(np.float64), B.astype(np.float64), R.astype(np.float64), h0


def transition_np(h, tok, W, B, kind):
    z = h @ W.T
    if kind == "preact":
        z = z + B[tok]
        h2, _ = np_activation(z)
    elif kind == "prestate":
        h2, _ = np_activation((h + B[tok]) @ W.T)
    else:
        raise ValueError(kind)
    return h2


def transition_torch(h, tok, W, B, kind):
    z = h @ W.T
    if kind == "preact":
        z = z + B[tok]
    elif kind == "prestate":
        z = (h + B[tok]) @ W.T
    else:
        raise ValueError(kind)
    h2, _ = phi_torch(z)
    return h2


def run_np(tokens, W, B, h0, kind, dtype=np.float64):
    h = h0.astype(dtype, copy=True)
    Wd = W.astype(dtype, copy=True)
    Bd = B.astype(dtype, copy=True)
    states, outs = [], []
    for tok in tokens:
        h = transition_np(h, int(tok), Wd, Bd, kind).astype(dtype, copy=True)
        states.append(h.copy())
        outs.append(None)
    return (h, states, outs)


def project(h, R):
    return R @ h


def main():
    W, B, R, h0 = build_params()
    Wt = torch.tensor(W, dtype=torch.float64)
    Bt = torch.tensor(B, dtype=torch.float64)

    # Sequence suite: 120 deterministic sequences length1..8, repeated-token and
    # explicit [1,2,3,4]+[5,6] coverage.
    rng = np.random.default_rng(4242)
    seqs = [[1, 2, 3, 4, 5, 6], [0, 0, 0, 0], [2, 2, 3, 3, 4, 4],
            [5, 4, 3, 2, 1, 0], [1, 2, 1, 2, 1, 2]]
    while len(seqs) < 120:
        L = int(rng.integers(1, LMAX + 1))
        seqs.append([int(x) for x in rng.integers(0, V, size=L)])
    seqs = seqs[:120]

    results = {}
    for kind in ("preact", "prestate"):
        # full reference and every split
        n_comp = 0
        max_state = 0.0
        max_out = 0.0
        max_serial = 0.0
        max_empty = 0.0
        max_full = 0.0
        for seq in seqs:
            full_s = []
            h = h0.copy()
            for tok in seq:
                h = transition_np(h, tok, W, B, kind)
                full_s.append(h.copy())
            full_out = np.stack([project(x, R) for x in full_s]) if full_s else np.zeros((0, V))
            L = len(seq)
            for split in range(L + 1):
                hp = h0.copy()
                pref = []
                for tok in seq[:split]:
                    hp = transition_np(hp, tok, W, B, kind)
                    pref.append(hp.copy())
                # serialization boundary
                hb = hp.astype(np.float64).tobytes()
                hp2 = np.frombuffer(hb, dtype=np.float64).copy()
                max_serial = max(max_serial, float(np.max(np.abs(hp2 - hp))))
                hc = hp2
                suff = []
                for tok in seq[split:]:
                    hc = transition_np(hc, tok, W, B, kind)
                    suff.append(hc.copy())
                got = pref + suff
                if got:
                    arr = np.stack(got)
                    ref = np.stack(full_s)
                    ds = float(np.max(np.abs(arr - ref)))
                    max_state = max(max_state, ds)
                    outg = np.stack([project(x, R) for x in got])
                    max_out = max(max_out, float(np.max(np.abs(outg - full_out))))
                if split == 0:
                    max_empty = max(max_empty, float(np.max(np.abs(hc - full_s[-1]))))
                if split == L:
                    max_full = max(max_full, float(np.max(np.abs(hp - full_s[-1]))))
                n_comp += 1

        # Batch processing and single-vs-batch independence on all suite.
        BATCH = 17
        max_batch = 0.0
        for start in range(0, len(seqs), BATCH):
            chunk = seqs[start:start + BATCH]
            hb = np.repeat(h0[None, :], len(chunk), axis=0)
            maxL = max(len(s) for s in chunk)
            for t in range(maxL):
                for i, seq in enumerate(chunk):
                    if t < len(seq):
                        hb[i] = transition_np(hb[i], seq[t], W, B, kind)
            for i, seq in enumerate(chunk):
                hsingle = h0.copy()
                for tok in seq:
                    hsingle = transition_np(hsingle, tok, W, B, kind)
                max_batch = max(max_batch, float(np.max(np.abs(hb[i] - hsingle))))

        # NumPy vs torch backend FP64.
        max_torch64 = 0.0
        for seq in seqs[:30]:
            ht = torch.zeros(N, dtype=torch.float64)
            hn = h0.copy()
            for tok in seq:
                with torch.no_grad():
                    xt = torch.tensor(B[tok], dtype=torch.float64)
                    z = ht @ Wt.T + xt
                    if kind == "prestate":
                        z = (ht + xt) @ Wt.T
                    ht, _ = phi_torch(z)
                hn = transition_np(hn, tok, W, B, kind)
                max_torch64 = max(max_torch64, float(np.max(np.abs(ht.numpy() - hn))))

        # FP32 state/reference trajectory difference (same ops, dtype cast).
        max_fp32 = 0.0
        max_fp32_out = 0.0
        for seq in seqs:
            h64 = h0.copy()
            h32 = h0.astype(np.float32)
            W32, B32 = W.astype(np.float32), B.astype(np.float32)
            for tok in seq:
                h64 = transition_np(h64, tok, W, B, kind)
                z = h32 @ W32.T
                if kind == "preact":
                    z = z + B32[tok]
                    h32, _ = np_activation(z)
                else:
                    h32, _ = np_activation((h32 + B32[tok]) @ W32.T)
                max_fp32 = max(max_fp32, float(np.max(np.abs(h64 - h32.astype(np.float64)))))
                max_fp32_out = max(max_fp32_out,
                                   float(np.max(np.abs(project(h64, R) - project(h32.astype(np.float64), R)))))

        passed = (max_state <= FP64_TOL and max_out <= FP64_TOL and
                  max_serial <= 1e-15 and max_empty <= FP64_TOL and max_full <= FP64_TOL and
                  max_batch <= 1e-15 and max_torch64 <= FP64_TOL and
                  max_fp32 <= FP32_TOL and max_fp32_out <= FP32_TOL)
        results[kind] = {
            "n_sequences": len(seqs), "n_split_comparisons": n_comp,
            "fp64_state_max_abs_diff": max_state,
            "fp64_output_max_abs_diff": max_out,
            "serialization_max_abs_diff": max_serial,
            "empty_prefix_max_abs_diff": max_empty,
            "full_prefix_max_abs_diff": max_full,
            "batch_independence_max_abs_diff": max_batch,
            "numpy_vs_torch_fp64_max_abs_diff": max_torch64,
            "fp32_state_max_abs_diff": max_fp32,
            "fp32_output_max_abs_diff": max_fp32_out,
            "tolerances": {"fp64": FP64_TOL, "fp32": FP32_TOL},
            "pass": bool(passed),
        }
        print(kind, json.dumps(results[kind], indent=2))

    out = {
        "study": "sc_sequential_arc_v1_sc_ab02",
        "description": "Prefix split equivalence correctness control for fixed-W/B sequential ARC interface",
        "width": N, "vocab": V, "sequences": len(seqs),
        "explicit_test_sequence": [1, 2, 3, 4, 5, 6],
        "dtype_tolerances": {"fp64": FP64_TOL, "fp32": FP32_TOL},
        "results": results,
        "pass": all(v["pass"] for v in results.values()),
    }
    (HERE / "sc_ab02_prefix_split_equivalence.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8")
    assert out["pass"], out
    print("SC_AB02_PASS")


if __name__ == "__main__":
    main()
