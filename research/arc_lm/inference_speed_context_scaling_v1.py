"""Sequence-length speed scaling: derived fused kernel vs TF eager at T=64..512.

Uses the existing K3_M3_D240 fused kernel (v1 single-block) and TFTeacher ctx=512
(random weights, same GPU). Reports interleaved min/median per-batch latency.
"""
from __future__ import annotations
import json
import statistics
import time
from pathlib import Path
import torch

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from arc_lm_v1 import TFTeacher
from fused_mm_inference_v1 import NVRTC, Driver, CUDA_SRC, make_buffers

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

def main():
    device = torch.device("cuda")
    torch.cuda.init()
    torch.manual_seed(0)
    model = MultiMatrixStepLM(256, D=240, n_mats=3, inner_steps=3, norm="rms").to(device)
    model.eval()
    emb, Wt, gamma, headWt, head_b = make_buffers(model)
    drv = Driver(NVRTC().compile(CUDA_SRC, arch="compute_86"))
    torch.manual_seed(0)
    tf = TFTeacher(256, d=384, heads=6, layers=2, ff=1024, ctx=512).to(device)
    tf.eval()
    res = {"study": "inference_speed_context_scaling_v1", "random_weights": True,
           "mm_params": sum(p.numel() for p in model.parameters()),
           "mm_mac_per_token": model.mac_per_token(),
           "tf_params": tf.params(), "tf_ctx": 512, "results": {}}
    for T in (64, 128, 256, 512):
        tok = torch.randint(0, 256, (1, T), device=device, dtype=torch.long)
        out = torch.empty((1, T, 256), device=device, dtype=torch.float32)
        stream = torch.cuda.current_stream().cuda_stream
        def run_mm():
            drv.launch(tok, emb, Wt, gamma, headWt, head_b, out, T, stream=stream)
        with torch.no_grad():
            for _ in range(3):
                run_mm(); tf(tok)
        torch.cuda.synchronize()
        n_it = 20 if T <= 128 else 10
        mm_rounds, tf_rounds = [], []
        for r in range(5):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(n_it):
                run_mm()
            torch.cuda.synchronize(); mm_rounds.append((time.perf_counter() - t0) / n_it)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.no_grad():
                for _ in range(n_it):
                    tf(tok)
            torch.cuda.synchronize(); tf_rounds.append((time.perf_counter() - t0) / n_it)
        mm_min, tf_min = min(mm_rounds), min(tf_rounds)
        mm_med, tf_med = statistics.median(mm_rounds), statistics.median(tf_rounds)
        res["results"][str(T)] = {
            "mm_min_s": mm_min, "mm_median_s": mm_med,
            "tf_min_s": tf_min, "tf_median_s": tf_med,
            "speedup_min": tf_min / mm_min, "speedup_median": tf_med / mm_med,
        }
        print(f"T={T}: mm {mm_min*1000:.3f}/{mm_med*1000:.3f}ms tf {tf_min*1000:.3f}/{tf_med*1000:.3f}ms "
              f"speedup min {tf_min/mm_min:.2f}x med {tf_med/mm_med:.2f}x", flush=True)
    res["limits"] = ("Random weights, batch1; TF uses ctx=512 (learned pos table larger than ctx64 baseline); "
                     "derived fused kernel K3_M3_D240 (not final input-bottleneck model). Directional scaling test.")
    (RESULTS / "inference_speed_context_scaling_v1.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
