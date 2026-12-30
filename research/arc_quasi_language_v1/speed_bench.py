"""Controlled CPU single-thread FP32 inference speed: ARC vs matched GPTs.

Runs after training with saved weights. Batch of 512 deterministic test
contexts; times end-to-end encode + forward + decode/argmax (and forward-only
rollout/network for reference), median over 50 reps after 5 warmups. Both
models run on the same CPU, single BLAS/PyTorch thread, FP32. ARC has no GPU
implementation here; GPU Transformer speed is out of scope.
"""
from __future__ import annotations
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from arc.core import rollout  # noqa: E402
from language_data import CTX, VOCAB, arc_inputs_from_ids, bits_for_ids, get_data  # noqa: E402
from baseline_transformer_language import CONFIGS, CausalGPT  # noqa: E402

B = 512
WARMUP = 5
REPS = 50
CODES = bits_for_ids(np.arange(VOCAB)).astype(np.float32)
TIMES = np.arange(4)


def median_ms(fn):
    for _ in range(WARMUP):
        fn()
    ts = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts)), float(np.min(ts)), float(np.max(ts))


def bench_arc(width, seed, wtag="arc_lang_v1"):
    data = get_data()
    ids = data["test_eval"]["x_ids"][:B].astype(np.int64)
    bits = np.stack([bits_for_ids(ids[:, j]).astype(np.float32).reshape(B, 4) for j in range(CTX)], axis=1).reshape(B, 16)
    x = np.zeros((B, width), dtype=np.float32)
    x[:, :16] = bits
    wpath = HERE / "weights" / f"arc_N{width}_s{seed}.npz"
    w = np.load(wpath)["w"].astype(np.float32)

    def encode_only():
        bb = np.stack([bits_for_ids(ids[:, j]).astype(np.float32).reshape(B, 4) for j in range(CTX)], axis=1).reshape(B, 16)
        xx = np.zeros((B, width), dtype=np.float32)
        xx[:, :16] = bb
        return xx

    def rollout_only():
        return rollout(x, w, 4)[:, TIMES]

    def e2e():
        xx = encode_only()
        pred = rollout(xx, w, 4)[:, TIMES]
        d2 = ((pred[:, None, :] - CODES[None, :, :]) ** 2).sum(-1)
        return np.argmin(d2, axis=1)

    med, mn, mx = median_ms(e2e)
    fmed, fmn, fmx = median_ms(rollout_only)
    return {
        "model": f"ARC_N{width}", "seed": seed, "width": width,
        "params": width * width, "mac_per_prediction": 4 * width * width,
        "batch": B, "dtype": "float32", "threads": 1,
        "e2e_ms_per_batch_median": med, "e2e_ms_per_batch_min": mn, "e2e_ms_per_batch_max": mx,
        "e2e_ms_per_window_median": med / B,
        "forward_only_ms_per_batch_median": fmed,
        "forward_only_ms_per_window_median": fmed / B,
        "decode_checksum": int(np.sum(e2e() % 16)),
    }


def bench_tf(model_name, seed, ttag="tf_lang_v1"):
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    data = get_data()
    ids = data["test_eval"]["x_ids"][:B].astype(np.int64)
    cfg = CONFIGS[model_name]
    net = CausalGPT(VOCAB, CTX, cfg["d"], cfg["heads"], cfg["layers"], cfg["ff"])
    state = torch.load(HERE / "weights" / f"{ttag}_{model_name}_s{seed}.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(state)
    net.eval()
    x = torch.tensor(ids, dtype=torch.long)

    def fwd_only():
        with torch.no_grad():
            return net(x)[:, -1, :]

    def e2e():
        with torch.no_grad():
            logits = net(x)[:, -1, :]
            return logits.argmax(dim=-1)

    med, mn, mx = median_ms(e2e)
    fmed, fmn, fmx = median_ms(fwd_only)
    params = int(sum(p.numel() for p in net.parameters()))
    return {
        "model": model_name, "seed": seed,
        "d_model": cfg["d"], "heads": cfg["heads"], "layers": cfg["layers"], "dim_ff": cfg["ff"],
        "params": params, "batch": B, "dtype": "float32", "threads": 1,
        "e2e_ms_per_batch_median": med, "e2e_ms_per_batch_min": mn, "e2e_ms_per_batch_max": mx,
        "e2e_ms_per_window_median": med / B,
        "forward_only_ms_per_batch_median": fmed,
        "forward_only_ms_per_window_median": fmed / B,
        "decode_checksum": int(torch.sum(e2e()).item() % 16),
    }


def main():
    seeds = [0, 1, 2]
    arc = []
    tf = []
    for w in (64, 128, 256):
        for s in seeds:
            r = bench_arc(w, s)
            arc.append(r)
            print("ARC", w, s, round(r["e2e_ms_per_batch_median"], 3))
    for name in ("TF_match_N64", "TF_match_N128", "TF_match_N256", "TF_strong_d64L4"):
        for s in seeds:
            r = bench_tf(name, s)
            tf.append(r)
            print(name, s, round(r["e2e_ms_per_batch_median"], 3))
    pairs = []
    for w, tname in ((64, "TF_match_N64"), (128, "TF_match_N128"), (256, "TF_match_N256")):
        a_ms = float(np.median([r["e2e_ms_per_batch_median"] for r in arc if r["width"] == w]))
        t_ms = float(np.median([r["e2e_ms_per_batch_median"] for r in tf if r["model"] == tname]))
        pairs.append({
            "arc": f"ARC_N{w}", "tf": tname,
            "arc_e2e_ms_batch_median_over_seeds": a_ms,
            "tf_e2e_ms_batch_median_over_seeds": t_ms,
            "tf_speedup_vs_arc": a_ms / t_ms,
            "arc_speedup_vs_tf": t_ms / a_ms,
        })
    strong_ms = float(np.median([r["e2e_ms_per_batch_median"] for r in tf if r["model"] == "TF_strong_d64L4"]))
    a256 = float(np.median([r["e2e_ms_per_batch_median"] for r in arc if r["width"] == 256]))
    pairs.append({
        "arc": "ARC_N256", "tf": "TF_strong_d64L4",
        "arc_e2e_ms_batch_median_over_seeds": a256,
        "tf_e2e_ms_batch_median_over_seeds": strong_ms,
        "tf_speedup_vs_arc": a256 / strong_ms,
        "arc_speedup_vs_tf": strong_ms / a256,
        "note": "not budget matched: strong ref has ~3.1x params and ~3.0x MAC/window",
    })
    out = {
        "study": "arc_quasi_language_speed_v1",
        "protocol": "CPU single thread FP32, batch512 test context4 windows, encode+forward+decode e2e; median of 50 reps after 5 warmups; same machine and BLAS/thread count for both.",
        "arc": arc, "transformer": tf, "pairs": pairs,
        "limits": "CPU-only; ARC has no GPU inference implementation in this study; wall timing excludes training and any future batching/vectorization differences; not a frontier speed claim.",
    }
    (HERE / "speed_bench.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(pairs, indent=2))


if __name__ == "__main__":
    main()
