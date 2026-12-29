"""Fused inference kernels v4 for the current best derived model
K3_M3_D266 e_in=32 (input-bottleneck bottlenecked embedding, 297,590 params).

Two NVRTC/Driver-API kernels built for D=266, V=256, M=3, I=3:
- mm_forward_sb: single block per sequence (1024 threads, warp-per-output
  row-major matvec, 3 shared syncs per inner step, precomputed E2=emb@inp^T).
- mm_forward_mb: 16-block-per-sequence persistent kernel for batch1. Each block
  caches its 17 rows of all 3 transition matrices and its 16 head rows in
  shared memory once per launch, so weights are never re-read from L2 across
  tokens; blocks synchronize with a software grid barrier (8 barriers/token).

Precomputing E2 = emb.weight @ inp.weight.T is exact mathematically (the
embedding bottleneck is linear); only floating-point reduction order differs
slightly. Verifies both kernels against the PyTorch model, then runs an
interleaved multi-round speed comparison vs PyTorch eager and TF d384 eager.
Derived-architecture inference optimization only; NOT Original ARC.
"""
from __future__ import annotations
import ctypes
import json
import os
import statistics
import time
from pathlib import Path
import torch

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from arc_lm_v1 import TFTeacher

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
TORCH_LIB = Path(torch.__file__).resolve().parent / "lib"

D = 266
V = 256
P = 16
RP = 17
HP = 16
MB_SHMEM_FLOATS = 3 * RP * D + HP * D + D + RP + D
MB_SHMEM_BYTES = MB_SHMEM_FLOATS * 4

SB_SRC = r"""
#define D 266
#define V 256
extern "C" __global__ void mm_forward_sb(const long long* tokens, const float* E2,
    const float* W, const float* gamma, const float* headW, const float* head_b,
    float* out, int T) {
  int b = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  __shared__ float h[D];
  __shared__ float z[D];
  __shared__ float g[D];
  __shared__ float red[9];
  if (tid < D) { h[tid] = 0.0f; g[tid] = gamma[tid]; }
  __syncthreads();
  const long long* tok = tokens + (long long)b * T;
  for (int t = 0; t < T; ++t) {
    long long id = tok[t];
    if (tid < D) h[tid] += E2[id * D + tid];
    __syncthreads();
    for (int i = 0; i < 3; ++i) {
      const float* Wm = W + (long long)i * D * D;
      for (int j = warp; j < D; j += 32) {
        const float* Wj = Wm + j * D;
        float acc = 0.0f;
        for (int k = lane; k < D; k += 32) acc += h[k] * Wj[k];
        acc += __shfl_down_sync(0xffffffffu, acc, 16);
        acc += __shfl_down_sync(0xffffffffu, acc, 8);
        acc += __shfl_down_sync(0xffffffffu, acc, 4);
        acc += __shfl_down_sync(0xffffffffu, acc, 2);
        acc += __shfl_down_sync(0xffffffffu, acc, 1);
        if (lane == 0) {
          if (j == 0 && i > 0) acc += (h[12] - h[13]) * 0.7071067811865476f;
          z[j] = acc;
        }
      }
      __syncthreads();
      float sq = (tid < D) ? z[tid] * z[tid] : 0.0f;
      sq += __shfl_down_sync(0xffffffffu, sq, 16);
      sq += __shfl_down_sync(0xffffffffu, sq, 8);
      sq += __shfl_down_sync(0xffffffffu, sq, 4);
      sq += __shfl_down_sync(0xffffffffu, sq, 2);
      sq += __shfl_down_sync(0xffffffffu, sq, 1);
      if (lane == 0) red[warp] = sq;
      __syncthreads();
      float s = 0.0f;
      #pragma unroll
      for (int w = 0; w < 9; ++w) s += red[w];
      float inv = rsqrtf(s * (1.0f / 266.0f) + 1e-5f);
      if (tid < D) {
        float zn = z[tid] * inv * g[tid];
        h[tid] = 0.5f * zn * (1.0f + erff(zn * 0.7071067811865476f));
      }
      __syncthreads();
    }
    for (int j = warp; j < V; j += 32) {
      const float* Hj = headW + j * D;
      float acc = 0.0f;
      for (int k = lane; k < D; k += 32) acc += h[k] * Hj[k];
      acc += __shfl_down_sync(0xffffffffu, acc, 16);
      acc += __shfl_down_sync(0xffffffffu, acc, 8);
      acc += __shfl_down_sync(0xffffffffu, acc, 4);
      acc += __shfl_down_sync(0xffffffffu, acc, 2);
      acc += __shfl_down_sync(0xffffffffu, acc, 1);
      if (lane == 0) out[((long long)b * T + t) * V + j] = acc + head_b[j];
    }
    __syncthreads();
  }
}
"""

MB_SRC = r"""
#define D 266
#define V 256
#define P 16
#define RP 17
#define HP 16
__device__ __forceinline__ void gbar(int* bar, int& gen) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    int a = atomicAdd(&bar[0], 1);
    if (a == P - 1) {
      bar[0] = 0;
      __threadfence();
      atomicAdd(&bar[1], 1);
    }
    gen += 1;
    while (*(volatile int*)&bar[1] < gen) { __nanosleep(64); }
    __threadfence();
  }
  __syncthreads();
}
extern "C" __global__ void mm_forward_mb(const long long* tokens, const float* E2,
    const float* W, const float* gamma, const float* headW, const float* head_b,
    float* out, int* bar, float* h_glob, float* psq, int T, int base) {
  int p = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gen = base;
  extern __shared__ float smem[];
  float* Wsh = smem;                       /* 3*RP*D */
  float* Hsh = Wsh + 3 * RP * D;           /* HP*D */
  float* gsh = Hsh + HP * D;               /* D */
  float* zloc = gsh + D;                   /* RP */
  float* hloc = zloc + RP;                 /* D */
  for (int idx = tid; idx < 3 * RP * D; idx += blockDim.x) {
    int m = idx / (RP * D);
    int rem = idx - m * (RP * D);
    int r = rem / D;
    int k = rem - r * D;
    int j = p * RP + r;
    Wsh[idx] = (j < D) ? W[((long long)m * D + j) * D + k] : 0.0f;
  }
  for (int idx = tid; idx < HP * D; idx += blockDim.x) {
    int r = idx / D;
    int k = idx - r * D;
    int j = p * HP + r;
    Hsh[idx] = headW[j * D + k];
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
    for (int i = 0; i < 3; ++i) {
      for (int j = tid; j < D; j += blockDim.x) hloc[j] = h_glob[j];
      __syncthreads();
      float bit = (i > 0) ? (hloc[12] - hloc[13]) * 0.7071067811865476f : 0.0f;
      for (int r = warp; r < RP; r += 8) {
        const float* Wr = Wsh + (i * RP + r) * D;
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
      if (tid == 0) psq[p] = sq;
      gbar(bar, gen);
      float total = 0.0f;
      #pragma unroll
      for (int q = 0; q < P; ++q) total += psq[q];
      float inv = rsqrtf(total * (1.0f / 266.0f) + 1e-5f);
      if (tid < RP) {
        int j = p * RP + tid;
        if (j < D) {
          float zn = zloc[tid] * inv * gsh[j];
          h_glob[j] = 0.5f * zn * (1.0f + erff(zn * 0.7071067811865476f));
        }
      }
      gbar(bar, gen);
    }
    for (int j = tid; j < D; j += blockDim.x) hloc[j] = h_glob[j];
    __syncthreads();
    for (int r = warp; r < HP; r += 8) {
      const float* Hr = Hsh + r * D;
      float acc = 0.0f;
      for (int k = lane; k < D; k += 32) acc += hloc[k] * Hr[k];
      acc += __shfl_down_sync(0xffffffffu, acc, 16);
      acc += __shfl_down_sync(0xffffffffu, acc, 8);
      acc += __shfl_down_sync(0xffffffffu, acc, 4);
      acc += __shfl_down_sync(0xffffffffu, acc, 2);
      acc += __shfl_down_sync(0xffffffffu, acc, 1);
      if (lane == 0) {
        int j = p * HP + r;
        out[(long long)t * V + j] = acc + head_b[j];
      }
    }
    gbar(bar, gen);
  }
}
"""


def compile_ptx(src, arch="compute_86"):
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(TORCH_LIB))
    lib = ctypes.CDLL(str(TORCH_LIB / "nvrtc64_120_0.dll"))
    lib.nvrtcCreateProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p,
                                       ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p,
                                       ctypes.c_void_p]
    lib.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                        ctypes.POINTER(ctypes.c_char_p)]
    lib.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    prog = ctypes.c_void_p()
    r = lib.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"mm.c", 0, None, None)
    if r != 0:
        raise RuntimeError(f"nvrtcCreateProgram {r}")
    opts = [f"--gpu-architecture={arch}"]
    arr = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
    r = lib.nvrtcCompileProgram(prog, len(opts), arr)
    lsz = ctypes.c_size_t()
    lib.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
    log = ctypes.create_string_buffer(lsz.value + 1)
    if lsz.value:
        lib.nvrtcGetProgramLog(prog, log)
    if r != 0:
        raise RuntimeError(f"nvrtcCompileProgram {r}: {log.value.decode(errors='replace')}")
    psz = ctypes.c_size_t()
    lib.nvrtcGetPTXSize(prog, ctypes.byref(psz))
    ptx = ctypes.create_string_buffer(psz.value)
    lib.nvrtcGetPTX(prog, ptx)
    return ptx.raw


class DriverV4:
    def __init__(self):
        self.lib = ctypes.WinDLL("nvcuda.dll")
        self.lib.cuInit.argtypes = [ctypes.c_uint]
        self.lib.cuInit(0)
        ctx = ctypes.c_void_p()
        self.lib.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.lib.cuCtxGetCurrent(ctypes.byref(ctx))
        if not ctx.value:
            dev = ctypes.c_int()
            self.lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
            self.lib.cuDeviceGet(ctypes.byref(dev), 0)
            self.lib.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
            self.lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev.value)
            self.lib.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
            self.lib.cuCtxSetCurrent(ctx)
        self.lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                                 ctypes.c_void_p, ctypes.c_char_p]
        self.lib.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
        self.funcs = {}
        self._bufs = []

    def add(self, name, ptx, max_dyn_shared=0):
        buf = ctypes.create_string_buffer(ptx)
        self._bufs.append(buf)
        mod = ctypes.c_void_p()
        r = self.lib.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p))
        if r != 0:
            raise RuntimeError(f"cuModuleLoadData {r}")
        fn = ctypes.c_void_p()
        r = self.lib.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode())
        if r != 0:
            raise RuntimeError(f"cuModuleGetFunction {r}")
        if max_dyn_shared:
            # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
            r = self.lib.cuFuncSetAttribute(fn, 8, int(max_dyn_shared))
            if r != 0:
                raise RuntimeError(f"cuFuncSetAttribute {r}")
        self.funcs[name] = fn

    def launch(self, name, grid, block, ptrs, ints, stream, shmem=0):
        cvals = [ctypes.c_uint64(t.data_ptr()) for t in ptrs] + [ctypes.c_int32(v) for v in ints]
        args = (ctypes.c_void_p * len(cvals))(*[ctypes.addressof(v) for v in cvals])
        r = self.lib.cuLaunchKernel(self.funcs[name], grid, 1, 1, block, 1, 1, shmem,
                                    ctypes.c_void_p(stream), args, None)
        if r != 0:
            raise RuntimeError(f"cuLaunchKernel {name} {r}")


def main():
    device = torch.device("cuda")
    torch.cuda.init()
    torch.manual_seed(0)
    model = MultiMatrixStepLM(256, D=D, n_mats=3, inner_steps=3, norm="rms",
                              e_in=32, feedback=1.0, activation="gelu").to(device)
    model.eval()
    W = model.W.detach().contiguous()
    gamma = model.gamma.detach().contiguous()
    headW = model.head.weight.detach().contiguous()
    head_b = model.head.bias.detach().contiguous()
    with torch.no_grad():
        E2 = (model.emb.weight @ model.inp.weight.t()).contiguous()  # (256, 266)

    drv = DriverV4()
    drv.add("mm_forward_sb", compile_ptx(SB_SRC))
    drv.add("mm_forward_mb", compile_ptx(MB_SRC), max_dyn_shared=MB_SHMEM_BYTES)
    stream = torch.cuda.current_stream().cuda_stream

    # correctness checks
    torch.manual_seed(1)
    tok1 = torch.randint(0, 256, (1, 8), device=device, dtype=torch.long)
    tok2 = torch.randint(0, 256, (2, 8), device=device, dtype=torch.long)
    with torch.no_grad():
        ref1 = model(tok1)
        ref2 = model(tok2)
    o1 = torch.empty_like(ref1)
    o2 = torch.empty_like(ref2)
    drv.launch("mm_forward_sb", 2, 1024, [tok2, E2, W, gamma, headW, head_b, o2], [8],
               stream)
    torch.cuda.synchronize()
    diff_sb = float((o2 - ref2).abs().max())

    bar = torch.zeros(2, dtype=torch.int32, device=device)
    h_glob = torch.zeros(D, dtype=torch.float32, device=device)
    psq = torch.zeros(P, dtype=torch.float32, device=device)
    bar_base = 0

    def run_mb(tok_t, out_t):
        nonlocal bar_base
        T = int(tok_t.shape[1])
        drv.launch("mm_forward_mb", P, 256,
                   [tok_t, E2, W, gamma, headW, head_b, out_t, bar, h_glob, psq],
                   [T, bar_base], stream, shmem=MB_SHMEM_BYTES)
        bar_base += 8 * T

    run_mb(tok1, o1)
    torch.cuda.synchronize()
    diff_mb = float((o1 - ref1).abs().max())

    # interleaved speed comparison vs TF d384 eager
    torch.manual_seed(0)
    tf = TFTeacher(256, d=384, heads=6, layers=2, ff=1024, ctx=64).to(device)
    tf.eval()
    T = 64
    res = {
        "study": "inference_speed_mm_kernel_v4",
        "device": str(device),
        "random_weights": True,
        "model": "derived K3_M3_D266_e_in32",
        "mm_params": sum(p.numel() for p in model.parameters()),
        "mm_mac_per_token": model.mac_per_token(),
        "tf_params": tf.params(),
        "tf_mac_per_token": 2949120,
        "kernel_max_abs_diff": {"sb": diff_sb, "mb": diff_mb},
        "mb_shmem_bytes": MB_SHMEM_BYTES,
    }
    for batch in (1, 32):
        tok = torch.randint(0, 256, (batch, T), device=device, dtype=torch.long)
        out = torch.empty((batch, T, 256), device=device, dtype=torch.float32)

        def run_sb():
            drv.launch("mm_forward_sb", batch, 1024,
                       [tok, E2, W, gamma, headW, head_b, out], [T], stream)

        methods = {
            "mm_torch_eager": lambda: model(tok),
            "mm_v4_sb_kernel": run_sb,
            "tf_eager": lambda: tf(tok),
        }
        if batch == 1:
            def run_mb64():
                src = bar_base
                run_mb(tok, out)
                assert bar_base == src + 8 * T
            methods["mm_v4_mb_kernel"] = run_mb64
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
                     "precomputed linear embedding product E2 (mathematically equivalent); "
                     "interleaved rounds; min/median across rounds because shared GPU has "
                     "transient external load. v4 kernel targets current best derived "
                     "K3_M3_D266 e_in32 model; directional benchmark, not equal-quality "
                     "trained inference.")
    (RESULTS / "inference_speed_mm_kernel_v4.json").write_text(
        json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("max abs diff sb", diff_sb, "mb", diff_mb)


if __name__ == "__main__":
    main()
