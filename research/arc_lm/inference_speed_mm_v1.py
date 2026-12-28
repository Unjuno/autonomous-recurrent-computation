"""GPU inference speed benchmark: best multi-matrix step-LM vs TF bytes d384.

Random initial weights (timing-only). batch=1, seq=64, full 64-token forward,
no KV cache for both models. Measures eager and CUDA-graph-replay timings.
This is a directional local benchmark, not an equal-quality trained decode test.
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import torch

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from arc_lm_v1 import TFTeacher

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def bench_eager(model, x, iters=20):
    model.eval()
    with torch.no_grad():
        for _ in range(5):
            model(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters


def bench_graph(model, x, iters=50):
    model.eval()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.no_grad():
        with torch.cuda.stream(s):
            for _ in range(3):
                model(x)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=s):
            model(x)
        torch.cuda.synchronize()
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            g.replay()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters


def main():
    device = torch.device("cuda")
    batch, seq = 1, 64
    torch.manual_seed(0)
    mm = MultiMatrixStepLM(256, D=240, n_mats=3, inner_steps=3, norm="rms").to(device)
    tf = TFTeacher(256, d=384, heads=6, layers=2, ff=1024, ctx=seq).to(device)
    x = torch.randint(0, 256, (batch, seq), device=device)
    res = {
        "study": "inference_speed_mm_v1",
        "device": str(device),
        "batch": batch,
        "seq": seq,
        "random_weights": True,
        "mm_params": sum(p.numel() for p in mm.parameters()),
        "mm_mac_per_token": mm.mac_per_token(),
        "tf_params": tf.params(),
        "tf_mac_per_token": 2949120,
    }
    for name, model in [("mm", mm), ("tf", tf)]:
        res[f"{name}_eager_seconds_per_batch"] = bench_eager(model, x)
        try:
            res[f"{name}_graph_seconds_per_batch"] = bench_graph(model, x)
        except Exception as exc:
            res[f"{name}_graph_error"] = repr(exc)
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
    for mode in ("eager", "graph"):
        if f"tf_{mode}_seconds_per_batch" in res and f"mm_{mode}_seconds_per_batch" in res:
            res[f"speedup_mm_over_tf_{mode}"] = (
                res[f"tf_{mode}_seconds_per_batch"] / res[f"mm_{mode}_seconds_per_batch"]
            )
    res["limits"] = ("Random initial weights; full 64-token forward without KV cache for both models; "
                     "timing-only directional benchmark, not equal-quality trained inference.")
    (RESULTS / "inference_speed_mm_v1.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
