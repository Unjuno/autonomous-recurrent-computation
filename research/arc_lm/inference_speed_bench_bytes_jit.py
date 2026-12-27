"""Byte-level forward-latency benchmark using torch.jit.script.

Measures eager vs TorchScript-scripted step-LM/TF on GPU/CPU. Directional only.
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


def bench(m, x, warmup=3, iters=10):
    m.eval()
    with torch.no_grad():
        for _ in range(warmup):
            m(x)
        if x.is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            m(x)
            if x.is_cuda:
                torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--out", type=str, default="inference_speed_bench_bytes_jit.json")
    args = ap.parse_args()
    dev = torch.device(args.device)
    torch.set_num_threads(4)
    x = torch.randint(0, VOCAB, (args.batch, args.seq), device=dev)
    step = ARCStepLM(VOCAB, width=1024, inner_steps=2, seed=0).to(dev).eval()
    tf = TFTeacher(VOCAB, d=384, heads=6, layers=2, ff=1024, ctx=args.seq).to(dev).eval()
    jstep = torch.jit.script(step)
    jtf = torch.jit.script(tf)
    with torch.no_grad():
        for _ in range(2):
            jstep(x)
            jtf(x)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_e_step = bench(step, x, 2, args.iters)
    t_e_tf = bench(tf, x, 2, args.iters)
    t_j_step = bench(jstep, x, 2, args.iters)
    t_j_tf = bench(jtf, x, 2, args.iters)
    out = {
        "study": "inference_speed_bench_bytes_jit",
        "device": str(dev), "batch": args.batch, "seq": args.seq, "iters": args.iters,
        "random_weights": True,
        "eager_step_seconds_per_batch": t_e_step,
        "eager_tf_seconds_per_batch": t_e_tf,
        "jit_step_seconds_per_batch": t_j_step,
        "jit_tf_seconds_per_batch": t_j_tf,
        "jit_speedup_step": t_e_step / t_j_step,
        "jit_speedup_tf": t_e_tf / t_j_tf,
        "speed_ratio_TF_over_stepLM_jit": t_j_tf / t_j_step,
        "speed_ratio_stepLM_over_TF_jit": t_j_step / t_j_tf,
        "limits": "Random initial weights; TorchScript scripted forward; not equal-quality/trained; directional only.",
    }
    (HERE / "results" / args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()