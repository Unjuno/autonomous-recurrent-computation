"""Inference speed scaling benchmarks (derived inference only; NOT Original ARC).

1) Context-length scaling: K2_M2_D315 fused sb kernel (v6) vs TFTeacher d384
   ctx=1024 eager for batch1 seq 64..1024 (no KV cache; full forward). TF has a
   larger positional table (ctx1024) than the target ctx64 baseline; both eval
   on the same random tokens. Shows our O(T) per-token kernel vs TF attention.
2) Width scaling: K2_M2_I2 e_in32 sb kernel at D=128..640 vs TF d96..384 eager
   at batch1 seq64 (random weights).
Shared GPU: interleaved rounds; min/median reported.
"""
from __future__ import annotations
import json
import statistics
import time
from pathlib import Path
import torch

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from arc_lm_v1 import TFTeacher
from fused_mm_inference_v6 import sb_src, compile_ptx, DriverV6

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def time_calls(fn, n_it=20, rounds=5):
    vals = []
    for _ in range(rounds):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_it):
            fn()
        torch.cuda.synchronize()
        vals.append((time.perf_counter() - t0) / n_it)
    return {"min_seconds": min(vals), "median_seconds": statistics.median(vals),
            "rounds": vals}


def main():
    device = torch.device("cuda")
    torch.cuda.init()
    torch.manual_seed(0)
    drv = DriverV6()
    stream = torch.cuda.current_stream().cuda_stream
    res = {"study": "inference_speed_scaling_v1", "device": str(device),
           "random_weights": True, "context_scaling": {}, "width_scaling": {}}

    # ---- 1) context length scaling, K2 D315 kernel vs TF d384 ctx1024 ----
    Dm, Mm, Im = 315, 2, 2
    drv.add("sb_ctx", compile_ptx(sb_src(Dm, Mm, Im)), symbol="mm_forward_sb")
    torch.manual_seed(0)
    m = MultiMatrixStepLM(256, D=Dm, n_mats=Mm, inner_steps=Im, norm="rms",
                          e_in=32).to(device).eval()
    Wt = m.W.detach().transpose(1, 2).contiguous()
    gamma = m.gamma.detach().contiguous()
    headWt = m.head.weight.detach().t().contiguous()
    head_b = m.head.bias.detach().contiguous()
    with torch.no_grad():
        E2 = (m.emb.weight @ m.inp.weight.t()).contiguous()
    torch.manual_seed(0)
    tf_long = TFTeacher(256, d=384, heads=6, layers=2, ff=1024, ctx=1024).to(device).eval()
    res["context_scaling"]["tf_ctx"] = 1024
    res["context_scaling"]["tf_params"] = tf_long.params()
    res["context_scaling"]["our_params"] = m.params()
    res["context_scaling"]["our_mac"] = m.mac_per_token()
    for T in (64, 128, 256, 512, 1024):
        tok = torch.randint(0, 256, (1, T), device=device, dtype=torch.long)
        out = torch.empty((1, T, 256), device=device, dtype=torch.float32)

        def run_our():
            drv.launch("sb_ctx", 1, 1024,
                       [tok, E2, Wt, gamma, headWt, head_b, out], [T], stream)

        def run_tf():
            with torch.no_grad():
                tf_long(tok)
        for _ in range(3):
            run_our(); run_tf()
        torch.cuda.synchronize()
        n_it = 30 if T <= 128 else (15 if T <= 512 else 8)
        our = time_calls(run_our, n_it=n_it, rounds=5)
        tf = time_calls(run_tf, n_it=n_it, rounds=5)
        res["context_scaling"][str(T)] = {
            "our": our, "tf": tf,
            "our_ms_per_token_median": our["median_seconds"] * 1000 / T,
            "tf_ms_per_token_median": tf["median_seconds"] * 1000 / T,
            "speedup_min": tf["min_seconds"] / our["min_seconds"],
            "speedup_median": tf["median_seconds"] / our["median_seconds"],
        }
        print(f"ctx T={T}: our med {our['median_seconds']*1000:.3f}ms tf med "
              f"{tf['median_seconds']*1000:.3f}ms speedup_med "
              f"{res['context_scaling'][str(T)]['speedup_median']:.2f}x", flush=True)

    # ---- 2) width scaling, batch1 seq64 ----
    our_by_d = {}
    for D in (128, 192, 315, 480, 640):
        name = f"sb_D{D}"
        drv.add(name, compile_ptx(sb_src(D, 2, 2)), symbol="mm_forward_sb")
        torch.manual_seed(0)
        mm = MultiMatrixStepLM(256, D=D, n_mats=2, inner_steps=2, norm="rms",
                               e_in=32).to(device).eval()
        Wt = mm.W.detach().transpose(1, 2).contiguous()
        gamma = mm.gamma.detach().contiguous()
        headWt = mm.head.weight.detach().t().contiguous()
        head_b = mm.head.bias.detach().contiguous()
        with torch.no_grad():
            E2 = (mm.emb.weight @ mm.inp.weight.t()).contiguous()
        tok = torch.randint(0, 256, (1, 64), device=device, dtype=torch.long)
        out = torch.empty((1, 64, 256), device=device, dtype=torch.float32)

        def run_our(D=D, name=name, tok=tok, out=out, E2=E2, Wt=Wt, gamma=gamma,
                    headWt=headWt, head_b=head_b):
            drv.launch(name, 1, 1024,
                       [tok, E2, Wt, gamma, headWt, head_b, out], [64], stream)
        for _ in range(3):
            run_our()
        torch.cuda.synchronize()
        t = time_calls(run_our, n_it=30, rounds=5)
        our_by_d[D] = {"params": mm.params(), "mac": mm.mac_per_token(), **t}
        print(f"width our D={D}: med {t['median_seconds']*1000:.3f}ms", flush=True)
    tf_by_d = {}
    for d in (96, 192, 384):
        torch.manual_seed(0)
        tf = TFTeacher(256, d=d, heads=4 if d <= 192 else 6, layers=2,
                       ff=2 * d, ctx=64).to(device).eval()
        tok = torch.randint(0, 256, (1, 64), device=device, dtype=torch.long)

        def run_tf(tf=tf, tok=tok):
            with torch.no_grad():
                tf(tok)
        for _ in range(3):
            run_tf()
        torch.cuda.synchronize()
        t = time_calls(run_tf, n_it=30, rounds=5)
        mac = 2 * (4 * d * d + 2 * 64 * d + 2 * d * (2 * d)) + d * 256
        tf_by_d[d] = {"params": tf.params(), "mac": mac, **t}
        print(f"width TF d={d}: med {t['median_seconds']*1000:.3f}ms", flush=True)
    res["width_scaling"] = {"our": our_by_d, "tf": tf_by_d,
                            "note": "TF family L2 ff=2d ctx64; our K2 M2I2 e_in32; batch1 seq64 full forward eager"}
    res["limits"] = ("Random initial weights; shared/noisy GPU interleaved rounds; full forward without KV "
                     "cache; TF ctx=1024 for context sweep (extra positional table) and TF ctx64 in width sweep; "
                     "our fused sb kernel v6; directional scaling benchmark only, derived architecture NOT ARC.")
    (RESULTS / "inference_speed_scaling_v1.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
