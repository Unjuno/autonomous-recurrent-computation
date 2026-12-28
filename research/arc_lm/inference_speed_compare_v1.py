"""Interleaved multi-round GPU inference speed comparison (random weights).

Compares derived K3_M3_D240 (296,176 params / 234,240 MAC) against TF bytes
d384 (2,983,680 params) at batch1/32 seq64:
  - torch eager (no_grad) and torch CUDA graph replay
  - fused NVRTC/Driver kernels: single-block col-major (v1/v2 SB_SRC),
    single-block row-major float4 (v3), multi-block barrier (v2 MB, batch1)
  - TF PyTorch eager
Rounds are interleaved and rotated; min and median across rounds are reported
to reduce sensitivity to transient external GPU load.
"""
from __future__ import annotations
import json
import statistics
import time
from pathlib import Path
import torch

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from arc_lm_v1 import TFTeacher
from fused_mm_inference_v2 import compile_ptx, DriverModule, MB_SRC, SB_SRC
from fused_mm_inference_v3 import SRC as V3_SRC

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def main():
    device = torch.device("cuda")
    torch.cuda.init()
    torch.manual_seed(0)
    model = MultiMatrixStepLM(256, D=240, n_mats=3, inner_steps=3, norm="rms").to(device)
    model.eval()
    emb = model.emb.weight.detach().contiguous()
    W = model.W.detach()
    Wt = W.transpose(1, 2).contiguous()
    Wrow = W.contiguous()
    gamma = model.gamma.detach().contiguous()
    headW = model.head.weight.detach().contiguous()
    headWt = model.head.weight.detach().t().contiguous()
    head_b = model.head.bias.detach().contiguous()

    drv = DriverModule()
    drv.add("mm_forward", compile_ptx(SB_SRC))
    drv.add("mm_forward_mb", compile_ptx(MB_SRC))
    drv.add("mm_forward_v3", compile_ptx(V3_SRC.replace("void mm_forward(", "void mm_forward_v3(")))

    # verify kernels
    tchk = torch.randint(0, 256, (1, 8), device=device, dtype=torch.long)
    with torch.no_grad():
        ref = model(tchk)
    ochk = torch.empty_like(ref)
    stream = torch.cuda.current_stream().cuda_stream
    drv.launch("mm_forward", 1, 1024, [tchk, emb, Wt, gamma, headWt, head_b, ochk], [8], stream)
    torch.cuda.synchronize(); diff_v1 = float((ochk - ref).abs().max())
    ochk.zero_()
    drv.launch("mm_forward_v3", 1, 1024, [tchk, emb, Wrow, gamma, headW, head_b, ochk], [8], stream)
    torch.cuda.synchronize(); diff_v3 = float((ochk - ref).abs().max())
    ochk.zero_()
    bar = torch.zeros(2, dtype=torch.int32, device=device)
    hg = torch.zeros(240, dtype=torch.float32, device=device)
    psq = torch.zeros(8, dtype=torch.float32, device=device)
    drv.launch("mm_forward_mb", 8, 256,
               [tchk, emb, Wt, gamma, headWt, head_b, ochk, bar, hg, psq], [8], stream)
    torch.cuda.synchronize(); diff_mb = float((ochk - ref).abs().max())

    torch.manual_seed(0)
    tf = TFTeacher(256, d=384, heads=6, layers=2, ff=1024, ctx=64).to(device)
    tf.eval()

    T = 64
    res = {
        "study": "inference_speed_compare_v1",
        "device": str(device),
        "random_weights": True,
        "mm_params": sum(p.numel() for p in model.parameters()),
        "mm_mac_per_token": model.mac_per_token(),
        "tf_params": tf.params(),
        "tf_mac_per_token": 2949120,
        "kernel_max_abs_diff": {"v1_sb": diff_v1, "v3_rm": diff_v3, "v2_mb": diff_mb},
    }
    torch.cuda.synchronize()
    for batch in (1, 32):
        tok = torch.randint(0, 256, (batch, T), device=device, dtype=torch.long)
        out = torch.empty((batch, T, 256), device=device, dtype=torch.float32)
        # torch CUDA graph capture of mm forward
        g_model = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(s):
            for _ in range(3):
                model(tok)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        with torch.no_grad():
            with torch.cuda.graph(g_model, stream=s):
                _ = model(tok)
        torch.cuda.synchronize()
        b1_bar = torch.zeros(2, dtype=torch.int32, device=device)
        b1_hg = torch.zeros(240, dtype=torch.float32, device=device)
        b1_psq = torch.zeros(8, dtype=torch.float32, device=device)

        stream = torch.cuda.current_stream().cuda_stream

        def run_v1():
            drv.launch("mm_forward", batch, 1024,
                       [tok, emb, Wt, gamma, headWt, head_b, out], [T], stream)

        def run_v3():
            drv.launch("mm_forward_v3", batch, 1024,
                       [tok, emb, Wrow, gamma, headW, head_b, out], [T], stream)

        def run_mb():
            b1_bar.zero_()
            drv.launch("mm_forward_mb", 8, 256,
                       [tok, emb, Wt, gamma, headWt, head_b, out, b1_bar, b1_hg, b1_psq],
                       [T], torch.cuda.current_stream().cuda_stream)

        methods = {
            "mm_torch_eager": lambda: model(tok),
            "mm_torch_graph": lambda: g_model.replay(),
            "mm_v1_sb_kernel": run_v1,
            "mm_v3_rm_kernel": run_v3,
            "tf_eager": lambda: tf(tok),
        }
        if batch == 1:
            methods["mm_v2_mb_kernel"] = run_mb
        # warmup
        with torch.no_grad():
            for name, fn in methods.items():
                for _ in range(3):
                    fn()
        torch.cuda.synchronize()
        n_it = 30 if batch == 1 else 15
        rounds = 7
        times = {name: [] for name in methods}
        names = list(methods.keys())
        for r in range(rounds):
            order = names[r % len(names):] + names[:r % len(names)]
            for name in order:
                fn = methods[name]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                if "torch" in name:
                    with torch.no_grad():
                        for _ in range(n_it):
                            fn()
                else:
                    for _ in range(n_it):
                        fn()
                torch.cuda.synchronize()
                times[name].append((time.perf_counter() - t0) / n_it)
        stats = {}
        for name, vals in times.items():
            stats[name] = {
                "min_seconds": min(vals),
                "median_seconds": statistics.median(vals),
                "rounds": vals,
            }
        tf_min = stats["tf_eager"]["min_seconds"]
        tf_med = stats["tf_eager"]["median_seconds"]
        for name, st in stats.items():
            st["speedup_vs_tf_eager_min"] = tf_min / st["min_seconds"]
            st["speedup_vs_tf_eager_median"] = tf_med / st["median_seconds"]
        res[f"batch{batch}_seq{T}"] = stats
        print(f"=== batch{batch} seq{T} ===", flush=True)
        for name, st in sorted(stats.items(), key=lambda kv: kv[1]["median_seconds"]):
            print(f"{name:18s} min={st['min_seconds']*1000:7.3f}ms med={st['median_seconds']*1000:7.3f}ms "
                  f"speedup_min={st['speedup_vs_tf_eager_min']:.3f}x "
                  f"speedup_med={st['speedup_vs_tf_eager_median']:.3f}x", flush=True)
    res["limits"] = ("Random initial weights; full T=64 forward without KV cache for TF; "
                     "PyTorch eager/graph and NVRTC/Driver fused kernels; interleaved rounds; "
                     "min/median reported because shared GPU has transient external load. "
                     "Directional benchmark, not equal-quality trained inference.")
    (RESULTS / "inference_speed_compare_v1.json").write_text(json.dumps(res, indent=2) + "\n",
                                                            encoding="utf-8")


if __name__ == "__main__":
    main()
