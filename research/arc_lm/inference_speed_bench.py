"""Preliminary CPU forward-latency benchmark: step-loop LM w2048 vs TF d768 L2.

Random initial weights (no trained checkpoints exist for these runs); measures only
architecture forward latency on CPU single-thread, batch=1, seq=64. This is NOT
equal-quality speed evidence and not a GPU result; only a directional measurement
for the final speed target.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(HERE))
from arc_lm_v1 import TFTeacher  # noqa: E402
from arc_step_lm_v1 import ARCStepLM  # noqa: E402

VOCAB = 2764


def bench(model, x, warmup=3, iters=10):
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
    args = ap.parse_args()
    torch.set_num_threads(1)
    dev = torch.device(args.device)
    x = torch.randint(0, VOCAB, (args.batch, args.seq), device=dev)
    step = ARCStepLM(VOCAB, width=2048, inner_steps=2, seed=0).to(dev)
    tf = TFTeacher(VOCAB, d=768, heads=8, layers=2, ff=2048, ctx=args.seq).to(dev)
    t_step = bench(step, x, 2, args.iters)
    t_tf = bench(tf, x, 2, args.iters)
    out = {
        "study": "inference_speed_bench", "device": str(dev), "threads": 1,
        "batch": args.batch, "seq": args.seq, "iters": args.iters,
        "random_weights": True,
        "step_lm_w2048_params": step.params(), "tf_d768_L2_params": tf.params(),
        "step_lm_seconds_per_batch": t_step, "tf_seconds_per_batch": t_tf,
        "step_lm_ms_per_token": t_step * 1000 / (args.batch * args.seq),
        "tf_ms_per_token": t_tf * 1000 / (args.batch * args.seq),
        "speed_ratio_TF_over_stepLM": t_tf / t_step,
        "speed_ratio_stepLM_over_TF": t_step / t_tf,
        "limits": "Random initial weights, CPU single thread, batch1 seq64; not equal-quality, not trained inference, not GPU; directional only.",
    }
    (HERE / "results" / "inference_speed_bench.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
