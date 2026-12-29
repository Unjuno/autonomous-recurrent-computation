"""Fused inference kernels v7: reduced-barrier persistent multi-block kernels.

Improvements over v6:
- Software barrier counters split onto separate 128B cache lines (bar[0] arrival,
  bar[32] release) to stop arrival atomics and spin-loads ping-ponging on the
  same L2 line.
- Per-model block count / threads configured to keep fp32 weights in shared
  memory while minimizing block count:
    K3_M3_D266: P=12 blocks, 256 threads, W+head in shared (99,044 B dynamic)
    K2_M2_D315: P=12 blocks, 256 threads, W+head in shared (98,388 B dynamic)
    K1_M1_D412: P=8 blocks, 512 threads, W in shared (~90 KB), head read from
                L2 directly (block-major 32 rows) to fit under 99KB opt-in.
- Barriers/token: K1 4, K2 6, K3 8 (2 per inner + token add + head end).
- sb kernel (batch>1) reused from v6 for verification/timing.

Verifies both kernels at T=8 and T=64 against PyTorch, then interleaved rounds
vs TF d384 eager. Derived architecture inference only; NOT Original ARC.
"""
from __future__ import annotations
import json
import os
import statistics
import time
from pathlib import Path
import torch

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from arc_lm_v1 import TFTeacher
from fused_mm_inference_v6 import sb_src, compile_ptx, DriverV6

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
V = 256

MODELS = {
    "K1_M1_D412": dict(D=412, M=1, INNER=1, P=16, THREADS=256, head_shared=True),
    "K2_M2_D315": dict(D=315, M=2, INNER=2, P=16, THREADS=256, head_shared=True),
    "K3_M3_D266": dict(D=266, M=3, INNER=3, P=16, THREADS=256, head_shared=True),
}


def layout(cfg):
    D, P = cfg["D"], cfg["P"]
    RP = (D + P - 1) // P
    HP = (V + P - 1) // P
    return RP, HP


def mb_shmem_bytes(cfg):
    D, M = cfg["D"], cfg["M"]
    RP, HP = layout(cfg)
    head_floats = HP * D if cfg["head_shared"] else 0
    nw = cfg["THREADS"] // 32
    return (M * RP * D + head_floats + D + RP + D + (nw if RP > 32 else 0)) * 4


def mb_src_v7(cfg):
    D, M, INNER, P, THREADS = (cfg["D"], cfg["M"], cfg["INNER"], cfg["P"],
                               cfg["THREADS"])
    RP, HP = layout(cfg)
    head_shared = 1 if cfg["head_shared"] else 0
    NW = THREADS // 32
    return r"""
#define D %(D)d
#define V 256
#define M %(M)d
#define INNER %(INNER)d
#define P %(P)d
#define RP %(RP)d
#define HP %(HP)d
#define HSHARED %(HSHARED)d
#define NW %(NW)d
__device__ __forceinline__ void gbar(int* bar, int& gen) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    int a = atomicAdd(&bar[0], 1);
    if (a == P - 1) {
      bar[0] = 0;
      __threadfence();
      atomicAdd(&bar[32], 1);
    }
    gen += 1;
    while (*(volatile int*)&bar[32] < gen) { }
    __threadfence();
  }
  __syncthreads();
}
extern "C" __global__ __launch_bounds__(%(THREADS)d) void mm_forward_mb(
    const long long* tokens, const float* E2,
    const float* W, const float* gamma, const float* headW, const float* head_b,
    float* out, int* bar, float* h_glob, float* psq, int T, int base) {
  int p = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gen = base;
  extern __shared__ float smem[];
  float* Wsh = smem;                       /* M*RP*D */
  float* Hsh = Wsh + M * RP * D;           /* HP*D if HSHARED */
  float* gsh = Hsh + HSHARED * HP * D;     /* D */
  float* zloc = gsh + D;                   /* RP */
  float* hloc = zloc + RP;                 /* D */
  float* sqred = hloc + D;                 /* NW if RP > 32 */
  for (int idx = tid; idx < M * RP * D; idx += blockDim.x) {
    int m = idx / (RP * D);
    int rem = idx - m * (RP * D);
    int r = rem / D;
    int k = rem - r * D;
    int j = p * RP + r;
    Wsh[idx] = (j < D) ? W[((long long)m * D + j) * D + k] : 0.0f;
  }
  if (HSHARED) {
    for (int idx = tid; idx < HP * D; idx += blockDim.x) {
      int r = idx / D;
      int k = idx - r * D;
      int j = p * HP + r;
      Hsh[idx] = (j < V) ? headW[j * D + k] : 0.0f;
    }
  }
  for (int j = tid; j < D; j += blockDim.x) gsh[j] = gamma[j];
  __syncthreads();
  for (int t = 0; t < T; ++t) {
    long long id = tokens[t];
    if (p == 0) {
      for (int j = tid; j < D; j += blockDim.x) {
        float add = E2[id * D + j];
        h_glob[j] = (t == 0) ? add : (h_glob[j] + add);
      }
    }
    gbar(bar, gen);
    for (int i = 0; i < INNER; ++i) {
      int m = i %% M;
      for (int j = tid; j < D; j += blockDim.x) hloc[j] = __ldcg(&h_glob[j]);
      __syncthreads();
      float bit = (i > 0) ? (hloc[12] - hloc[13]) * 0.7071067811865476f : 0.0f;
      for (int r = warp; r < RP; r += NW) {
        const float* Wr = Wsh + (m * RP + r) * D;
        float acc = 0.0f;
        for (int k = lane; k < D; k += 32) acc += hloc[k] * Wr[k];
        acc += __shfl_down_sync(0xffffffffu, acc, 16);
        acc += __shfl_down_sync(0xffffffffu, acc, 8);
        acc += __shfl_down_sync(0xffffffffu, acc, 4);
        acc += __shfl_down_sync(0xffffffffu, acc, 2);
        acc += __shfl_down_sync(0xffffffffu, acc, 1);
        if (lane == 0) {
          if (p == 0 && r == 0 && i > 0) acc += bit;
          zloc[r] = acc;
        }
      }
      __syncthreads();
      float sq = 0.0f;
      if (tid < RP) {
        int j = p * RP + tid;
        if (j < D) sq = zloc[tid] * zloc[tid];
      }
      sq += __shfl_down_sync(0xffffffffu, sq, 16);
      sq += __shfl_down_sync(0xffffffffu, sq, 8);
      sq += __shfl_down_sync(0xffffffffu, sq, 4);
      sq += __shfl_down_sync(0xffffffffu, sq, 2);
      sq += __shfl_down_sync(0xffffffffu, sq, 1);
#if RP > 32
      if (lane == 0) sqred[warp] = sq;
      __syncthreads();
      if (tid == 0) {
        float bs = 0.0f;
        #pragma unroll
        for (int w = 0; w < NW; ++w) bs += sqred[w];
        psq[p] = bs;
      }
#else
      if (tid == 0) psq[p] = sq;
#endif
      gbar(bar, gen);
      float total = 0.0f;
      #pragma unroll
      for (int q = 0; q < P; ++q) total += __ldcg(&psq[q]);
      float inv = rsqrtf(total * (1.0f / %(D)f) + 1e-5f);
      if (tid < RP) {
        int j = p * RP + tid;
        if (j < D) {
          float zn = zloc[tid] * inv * gsh[j];
          h_glob[j] = 0.5f * zn * (1.0f + erff(zn * 0.7071067811865476f));
        }
      }
      gbar(bar, gen);
    }
    for (int j = tid; j < D; j += blockDim.x) hloc[j] = __ldcg(&h_glob[j]);
    __syncthreads();
    for (int r = warp; r < HP; r += NW) {
      int j = p * HP + r;
      if (j < V) {
        const float* Hr = HSHARED ? (Hsh + r * D) : (headW + j * D);
        float acc = 0.0f;
        for (int k = lane; k < D; k += 32) acc += hloc[k] * Hr[k];
        acc += __shfl_down_sync(0xffffffffu, acc, 16);
        acc += __shfl_down_sync(0xffffffffu, acc, 8);
        acc += __shfl_down_sync(0xffffffffu, acc, 4);
        acc += __shfl_down_sync(0xffffffffu, acc, 2);
        acc += __shfl_down_sync(0xffffffffu, acc, 1);
        if (lane == 0) out[(long long)t * V + j] = acc + head_b[j];
      }
    }
    gbar(bar, gen);
  }
}
""" % dict(D=D, M=M, INNER=INNER, P=P, RP=RP, HP=HP, HSHARED=head_shared,
           NW=NW, THREADS=THREADS)


def main():
    device = torch.device("cuda")
    torch.cuda.init()
    torch.manual_seed(0)
    tf = TFTeacher(256, d=384, heads=6, layers=2, ff=1024, ctx=64).to(device)
    tf.eval()
    drv = DriverV6()
    stream = torch.cuda.current_stream().cuda_stream
    T = 64
    res = {
        "study": "inference_speed_mm_kernel_v7",
        "device": str(device),
        "random_weights": True,
        "tf_params": tf.params(),
        "tf_mac_per_token": 2949120,
        "models": {},
    }
    for model_name, cfg in MODELS.items():
        Dm, Mm, Im, P, THREADS = (cfg["D"], cfg["M"], cfg["INNER"], cfg["P"],
                                  cfg["THREADS"])
        sb_name = f"sb_{model_name}"
        mb_name = f"mb_{model_name}"
        shmem = mb_shmem_bytes(cfg)
        drv.add(sb_name, compile_ptx(sb_src(Dm, Mm, Im)), symbol="mm_forward_sb")
        drv.add(mb_name, compile_ptx(mb_src_v7(cfg)), symbol="mm_forward_mb",
                max_dyn_shared=shmem)
        torch.manual_seed(0)
        model = MultiMatrixStepLM(256, D=Dm, n_mats=Mm, inner_steps=Im,
                                  norm="rms", e_in=32, feedback=1.0,
                                  activation="gelu").to(device)
        model.eval()
        W = model.W.detach().contiguous()
        Wt = W.transpose(1, 2).contiguous()
        gamma = model.gamma.detach().contiguous()
        headW = model.head.weight.detach().contiguous()
        headWt = headW.t().contiguous()
        head_b = model.head.bias.detach().contiguous()
        with torch.no_grad():
            E2 = (model.emb.weight @ model.inp.weight.t()).contiguous()

        torch.manual_seed(1)
        tok1 = torch.randint(0, 256, (1, 8), device=device, dtype=torch.long)
        tok2 = torch.randint(0, 256, (2, 8), device=device, dtype=torch.long)
        tok64 = torch.randint(0, 256, (1, 64), device=device, dtype=torch.long)
        with torch.no_grad():
            ref1 = model(tok1)
            ref2 = model(tok2)
            ref64 = model(tok64)
        o2 = torch.empty_like(ref2)
        drv.launch(sb_name, 2, 1024, [tok2, E2, Wt, gamma, headWt, head_b, o2], [8], stream)
        torch.cuda.synchronize()
        diff_sb = float((o2 - ref2).abs().max())
        o64 = torch.empty_like(ref64)
        drv.launch(sb_name, 1, 1024, [tok64, E2, Wt, gamma, headWt, head_b, o64], [64], stream)
        torch.cuda.synchronize()
        diff_sb64 = float((o64 - ref64).abs().max())

        bar = torch.zeros(64, dtype=torch.int32, device=device)
        h_glob = torch.zeros(Dm, dtype=torch.float32, device=device)
        psq = torch.zeros(P, dtype=torch.float32, device=device)
        bar_base = 0
        barriers_per_tok = 2 * Im + 2

        def run_mb_factory(tok_t, out_t, Tval):
            def fn():
                nonlocal bar_base
                drv.launch(mb_name, P, THREADS,
                           [tok_t, E2, W, gamma, headW, head_b, out_t, bar, h_glob, psq],
                           [Tval, bar_base], stream, shmem=shmem)
                bar_base += barriers_per_tok * Tval
            return fn

        o1b = torch.empty_like(ref1)
        run_mb_t8 = run_mb_factory(tok1, o1b, 8)
        run_mb_t8()
        torch.cuda.synchronize()
        diff_mb = float((o1b - ref1).abs().max())
        o64b = torch.empty_like(ref64)
        run_mb_t64 = run_mb_factory(tok64, o64b, 64)
        run_mb_t64()
        torch.cuda.synchronize()
        diff_mb64 = float((o64b - ref64).abs().max())

        mres = {
            "model": model_name,
            "block_config": cfg,
            "params": sum(p.numel() for p in model.parameters()),
            "mac_per_token": model.mac_per_token(),
            "kernel_max_abs_diff": {"sb_t8": diff_sb, "sb_t64": diff_sb64,
                                    "mb_t8": diff_mb, "mb_t64": diff_mb64},
            "mb_shmem_bytes": shmem,
            "mb_barriers_per_token": barriers_per_tok,
        }
        for batch in (1, 32):
            tok = torch.randint(0, 256, (batch, T), device=device, dtype=torch.long)
            out = torch.empty((batch, T, 256), device=device, dtype=torch.float32)

            def run_sb():
                drv.launch(sb_name, batch, 1024,
                           [tok, E2, Wt, gamma, headWt, head_b, out], [T], stream)

            methods = {
                "mm_torch_eager": lambda: model(tok),
                "mm_v7_sb_kernel": run_sb,
                "tf_eager": lambda: tf(tok),
            }
            if batch == 1:
                methods["mm_v7_mb_kernel"] = run_mb_factory(tok, out, T)
            with torch.no_grad():
                for name, fn in methods.items():
                    for _ in range(3):
                        fn()
            torch.cuda.synchronize()
            n_it = 40 if batch == 1 else 20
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
            mres[f"batch{batch}_seq{T}"] = stats
            print(f"=== {model_name} batch{batch} seq{T} ===", flush=True)
            for name, st in sorted(stats.items(), key=lambda kv: kv[1]["median_seconds"]):
                print(f"{name:18s} min={st['min_seconds']*1000:7.3f}ms med={st['median_seconds']*1000:7.3f}ms "
                      f"speedup_min={st['speedup_vs_tf_eager_min']:.3f}x "
                      f"speedup_med={st['speedup_vs_tf_eager_median']:.3f}x", flush=True)
        res["models"][model_name] = mres
        print(f"{model_name} diff sb={diff_sb:.2e}/{diff_sb64:.2e} mb={diff_mb:.2e}/{diff_mb64:.2e} shmem={shmem}", flush=True)
    res["limits"] = ("Random initial weights; full T=64 forward without KV cache for TF; "
                     "precomputed linear embedding product E2 (mathematically equivalent); "
                     "interleaved rounds; min/median across rounds because shared GPU has "
                     "transient external load. Directional benchmark, not equal-quality "
                     "trained inference.")
    (RESULTS / "inference_speed_mm_kernel_v7.json").write_text(
        json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
