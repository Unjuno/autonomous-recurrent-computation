"""Preliminary byte-level (vocab 256) forward-latency benchmark: step-LM vs TF d384.

Random initial weights; measures architecture forward latency on the same
device/settings as inference_speed_bench.py (default CPU single thread, batch1,
seq64). This is NOT equal-quality speed evidence; directional measurement only.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from arc_lm_v1 import TFTeacher  # noqa: E402
from arc_step_lm_v1 import ARCStepLM  # noqa: E402

VOCAB = 256


def bench(model, x, warmup=2, iters=5):
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        dt = (time.perf_counter() - t0) / iters
    return dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", type=str, default="inference_speed_bench_bytes.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    dev = torch.device(args.device)
    x = torch.randint(0, VOCAB, (args.batch, args.seq), device=dev)
    step1024 = ARCStepLM(VOCAB, width=1024, inner_steps=2, seed=0).to(dev)
    step2048 = ARCStepLM(VOCAB, width=2048, inner_steps=2, seed=0).to(dev)
    tf = TFTeacher(VOCAB, d=384, heads=6, layers=2, ff=1024, ctx=args.seq).to(dev)
    t_1024 = bench(step1024, x, 2, args.iters)
    t_2048 = bench(step2048, x, 2, args.iters)
    t_tf = bench(tf, x, 2, args.iters)
    out = {
        "study": "inference_speed_bench_bytes",
        "device": str(dev), "threads": args.threads, "batch": args.batch, "seq": args.seq,
        "iters": args.iters, "random_weights": True,
        "step_lm_w1024_params": step1024.params(), "step_lm_w2048_params": step2048.params(),
        "tf_d384_bytes_params": tf.params(),
        "step_lm_w1024_seconds_per_batch": t_1024,
        "step_lm_w2048_seconds_per_batch": t_2048,
        "tf_d384_bytes_seconds_per_batch": t_tf,
        "speed_ratio_TF_over_stepLM_w1024": t_tf / t_1024,
        "speed_ratio_TF_over_stepLM_w2048": t_tf / t_2048,
        "speed_ratio_stepLM_w1024_over_TF": t_1024 / t_tf,
        "speed_ratio_stepLM_w2048_over_TF": t_2048 / t_tf,
        "limits": "Random initial weights; not equal-quality, not trained inference; directional architecture timing only. Same batch/seq/threads for all models.",
    }
    (HERE / "results" / args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
