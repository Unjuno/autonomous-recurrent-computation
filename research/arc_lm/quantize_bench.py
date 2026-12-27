"""Quantization benchmark for byte-level step-loop LM (derived architecture).

Loads a trained ARCStepLM checkpoint and compares fp32 / fp16 / dynamic-int8
on bpc and forward latency (CPU single thread, batch1 seq64). Directional only.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from arc_lm_v1 import batched, bpc, evaluate, load_bytes  # noqa: E402
from arc_step_lm_v1 import ARCStepLM  # noqa: E402


def bench(model, x, iters=5):
    model.eval()
    with torch.no_grad():
        for _ in range(2):
            model(x)
        if x.is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
            if x.is_cuda:
                torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--inner", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--out", type=str, default="quantize_bench.json")
    args = ap.parse_args()
    dev = torch.device(args.device)
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    x = torch.randint(0, data["vocab"], (1, args.seq), device=dev)
    base = ARCStepLM(data["vocab"], width=args.width, inner_steps=args.inner, seed=0).to(dev)
    base.load_state_dict(torch.load(args.ckpt, map_location=dev))
    base.eval()
    results = {}
    # fp32
    m = base
    t = bench(m, x, 2, args.iters)
    va = evaluate(m, data["val"], 4, args.seq, dev, batches=4)
    results["fp32"] = {"dtype": "float32", "val_bpc": bpc(va), "seconds_per_batch": t,
                       "params": m.params()}
    # fp16
    try:
        m16 = ARCStepLM(data["vocab"], width=args.width, inner_steps=args.inner, seed=0).to(dev)
        m16.load_state_dict(torch.load(args.ckpt, map_location=dev))
        m16 = m16.half()
        m16.eval()
        x16 = x.half() if dev.type == "cuda" else x  # keep fp32 input on cpu for safety
        t16 = bench(m16, x16 if dev.type == "cuda" else x, 2, args.iters)
        va16 = evaluate(m16, data["val"], 4, args.seq, dev, batches=4)
        results["fp16"] = {"dtype": "float16", "val_bpc": bpc(va16), "seconds_per_batch": t16,
                           "params": m16.params()}
    except Exception as e:
        results["fp16"] = {"error": repr(e)[:300]}
    # dynamic int8 (CPU only)
    if dev.type == "cpu":
        try:
            mint8 = torch.quantization.quantize_dynamic(base, {torch.nn.Linear}, dtype=torch.qint8)
            mint8.eval()
            t8 = bench(mint8, x, 2, args.iters)
            va8 = evaluate(mint8, data["val"], 4, args.seq, dev, batches=4)
            results["int8_dynamic"] = {"dtype": "qint8", "val_bpc": bpc(va8), "seconds_per_batch": t8,
                                       "params": mint8.params() if hasattr(mint8, "params") else None}
        except Exception as e:
            results["int8_dynamic"] = {"error": repr(e)[:300]}
    out = {"study": "quantize_bench", "device": str(dev), "width": args.width, "inner": args.inner,
           "seq": args.seq, "iters": args.iters, "random_weights": False, "results": results,
           "limits": "Single checkpoint; dynamic quantization may not support all layers; directional only."}
    (HERE / "results" / args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
PY