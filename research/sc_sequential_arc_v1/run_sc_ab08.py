"""SC-AB08 runtime/cache pilot: sequential ARC prefix carry vs full replay.

No training; fixed W (N=1024) and fixed B[N,4] identity injection of 4-bit
tokens. Measures cached extension from stored h_L (m=8 tokens) vs full prefill
of L+m=16 tokens, plus correctness equality, state bytes, analytic training
tape, and repeated synced GPU latency at batch1/batch512 for FP32 and BF16.
Interface is the derived sequential fixed-W/B ARC, not Original ARC one-shot.
No matched cached Transformer/GRU is benchmarked (interface/budget not matched).
"""
from __future__ import annotations
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research" / "arc_tinystories_prefix128_v1"))
from arc_core_torch_fast import _PhiFn  # noqa: E402

L = 8
M = 8
N = 1024
D = 4
WARMUP = 5
REPS = 50
BATCHES = (1, 512)
DTYPES = (("fp32", torch.float32), ("bf16", torch.bfloat16))


def fast_phi(z):
    return _PhiFn.apply(z)


def make_params(dtype, seed=8080):
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(N, N, generator=g))
    W = q.to(dtype=dtype, device="cuda")
    B = torch.zeros(N, D, dtype=dtype, device="cuda")
    for i in range(D):
        B[i, i] = 1.0
    return W, B


def transition(h, x, W, B):
    return fast_phi(h @ W.T + x @ B.T)


def process(h, tokens, W, B):
    # tokens (batch,T,D), h (batch,N)
    for t in range(tokens.shape[1]):
        h = transition(h, tokens[:, t, :], W, B)
    return h


def sync_median_range(fn):
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(REPS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts)), float(np.min(ts)), float(np.max(ts))


def main():
    assert torch.cuda.is_available()
    rows = []
    for dname, dtype in DTYPES:
        W, B = make_params(dtype)
        itemsize = torch.tensor([], dtype=dtype).element_size()
        for batch in BATCHES:
            g = torch.Generator(device="cpu")
            g.manual_seed(9000 + batch)
            tokens = (torch.randint(0, 2, (batch, L + M, D), generator=g) * 2 - 1).to(dtype=dtype, device="cuda")
            tokens_p = tokens[:, :L, :]
            tokens_e = tokens[:, L:, :]
            with torch.no_grad():
                h0 = torch.zeros(batch, N, dtype=dtype, device="cuda")
                hL = process(h0, tokens_p, W, B)
                h_full = process(h0, tokens, W, B)
                h_cached = process(hL, tokens_e, W, B)
                max_diff = float((h_full.float() - h_cached.float()).abs().max().item())

            def cached_fn():
                with torch.no_grad():
                    return process(hL, tokens_e, W, B)

            def full_fn():
                with torch.no_grad():
                    return process(torch.zeros(batch, N, dtype=dtype, device="cuda"), tokens, W, B)

            cm, cmin, cmax = sync_median_range(cached_fn)
            fm, fmin, fmax = sync_median_range(full_fn)
            mac_per_token = N * N + N * D
            row = {
                "dtype": dname, "itemsize": itemsize, "batch": batch,
                "prefix_L": L, "extension_m": M, "width_N": N, "input_dim_D": D,
                "cached_extension_ms_median": cm,
                "cached_extension_ms_min": cmin,
                "cached_extension_ms_max": cmax,
                "full_prefill_ms_median": fm,
                "full_prefill_ms_min": fmin,
                "full_prefill_ms_max": fmax,
                "full_over_cached_latency_ratio": fm / cm,
                "cached_speedup_vs_full": fm / cm,
                "state_bytes_per_sequence": N * itemsize,
                "state_bytes_batch": batch * N * itemsize,
                "cached_extension_MAC": M * mac_per_token,
                "full_prefill_MAC": (L + M) * mac_per_token,
                "MAC_saved_fraction": L / (L + M),
                "training_tape_full_bytes_per_sequence_analytic": 2 * (L + M) * N * itemsize,
                "training_tape_cached_bytes_per_sequence_analytic": 2 * M * N * itemsize,
                "max_abs_state_diff_full_vs_cached": max_diff,
                "warmup": WARMUP, "reps": REPS,
            }
            rows.append(row)
            print(dname, batch, "cached", round(cm, 4), "full", round(fm, 4),
                  "ratio", round(fm / cm, 3), "diff", max_diff, flush=True)
    out = {
        "study": "sc_sequential_arc_v1_ab08",
        "protocol": "FP32/BF16 CUDA inference no_grad; fixed QR-orthogonal W1024, fixed identity B[1024,4]; prefix8 + extension8; 5 warmups +50 synchronized reps; median/min/max; timing includes Python loop/launch overhead.",
        "device": torch.cuda.get_device_name(0),
        "params_bytes_fp32_analytic": N * N * 4,
        "rows": rows,
        "limits": "Analytic training tape counts state+derivative snapshots (2*T*N*itemsize) not full autograd allocator; state bytes inference; no matched cached Transformer/GRU compared (unequal interface/params); B/input injection used preact form; not Original ARC one-shot.",
    }
    (HERE / "sc_ab08_runtime_main.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
