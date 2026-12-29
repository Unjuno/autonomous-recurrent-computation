"""Optimized fused kernels v6 for K3_M3_D266 / K2_M2_D315 / K1_M1_D412.

Changes vs v5:
- gbar: tight-spin barrier (removed __nanosleep) and __ldcg L2-coherent reads of
  h_glob/psq after barriers (also fixes potential L1 stale-read hazard).
- sb: v1-style thread-per-output with G k-groups and 4-way unrolled accumulators
  (4 independent load chains) on transposed Wt/headWt for coalesced access; L and
  G chosen from D so all D outputs are covered by G*L <= 1024 threads.
- mb: shared-cached weights (row-major W) as in v5, but with fast barrier and
  correct L2 loads; 16 persistent blocks/batch1, 2*INNER+2 barriers per token.
- Long (T=64) correctness check in addition to T=8 for both kernels.
Derived-architecture inference only; NOT Original ARC.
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
V = 256
P = 16
HP = 16

MODELS = {
    "K3_M3_D266": dict(D=266, M=3, INNER=3, n_mats=3, inner=3),
    "K2_M2_D315": dict(D=315, M=2, INNER=2, n_mats=2, inner=2),
    "K1_M1_D412": dict(D=412, M=1, INNER=1, n_mats=1, inner=1),
}


def sb_params(D):
    L = ((D + 31) // 32) * 32
    G = 1024 // L
    chunk = (((D + G - 1) // G) + 3) & ~3
    return L, G, chunk


def sb_src(D, M, INNER):
    L, G, CHUNK = sb_params(D)
    nwsq = (D + 31) // 32
    return r"""
#define D %(D)d
#define V 256
#define M %(M)d
#define INNER %(INNER)d
#define L %(L)d
#define G %(G)d
#define CHUNK %(CHUNK)d
extern "C" __global__ __launch_bounds__(1024) void mm_forward_sb(const long long* tokens, const float* E2,
    const float* Wt, const float* gamma, const float* headWt, const float* head_b,
    float* out, int T) {
  int b = blockIdx.x;
  int tid = threadIdx.x;
  int q = tid / L;
  int lane = tid - q * L;
  __shared__ float h[D];
  __shared__ float g[D];
  __shared__ float part[G][L];
  __shared__ float red[32];
  if (tid < D) { h[tid] = 0.0f; g[tid] = gamma[tid]; }
  __syncthreads();
  const long long* tok = tokens + (long long)b * T;
  int k0 = q * CHUNK;
  int ke = (k0 + CHUNK < D) ? (k0 + CHUNK) : D;
  for (int t = 0; t < T; ++t) {
    long long id = tok[t];
    if (tid < D) h[tid] += E2[id * D + tid];
    __syncthreads();
    for (int i = 0; i < INNER; ++i) {
      float acc = 0.0f;
      if (q < G && lane < D && k0 < ke) {
        int j = lane;
        const float* Wj = Wt + (long long)(i %% M) * D * D + j;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        int k = k0;
        for (; k + 3 < ke; k += 4) {
          a0 += h[k + 0] * __ldg(&Wj[(k + 0) * D]);
          a1 += h[k + 1] * __ldg(&Wj[(k + 1) * D]);
          a2 += h[k + 2] * __ldg(&Wj[(k + 2) * D]);
          a3 += h[k + 3] * __ldg(&Wj[(k + 3) * D]);
        }
        for (; k < ke; ++k) a0 += h[k] * __ldg(&Wj[k * D]);
        acc = (a0 + a1) + (a2 + a3);
      }
      if (q < G && lane < D) part[q][lane] = acc;
      __syncthreads();
      float zval = 0.0f;
      if (tid < D) {
        float sacc = 0.0f;
        #pragma unroll
        for (int qq = 0; qq < G; ++qq) sacc += part[qq][tid];
        if (tid == 0 && i > 0) sacc += (h[12] - h[13]) * 0.7071067811865476f;
        zval = sacc;
      }
      float sq = (tid < D) ? zval * zval : 0.0f;
      sq += __shfl_down_sync(0xffffffffu, sq, 16);
      sq += __shfl_down_sync(0xffffffffu, sq, 8);
      sq += __shfl_down_sync(0xffffffffu, sq, 4);
      sq += __shfl_down_sync(0xffffffffu, sq, 2);
      sq += __shfl_down_sync(0xffffffffu, sq, 1);
      if ((tid & 31) == 0) red[tid >> 5] = sq;
      __syncthreads();
      float s = 0.0f;
      #pragma unroll
      for (int w = 0; w < %(NWSQ)d; ++w) s += red[w];
      float inv = rsqrtf(s * (1.0f / %(D)f) + 1e-5f);
      if (tid < D) {
        float zn = zval * inv * g[tid];
        h[tid] = 0.5f * zn * (1.0f + erff(zn * 0.7071067811865476f));
      }
      __syncthreads();
    }
    {
      float acc = 0.0f;
      if (q < G && lane < V && k0 < ke) {
        const float* Hj = headWt + lane;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        int k = k0;
        for (; k + 3 < ke; k += 4) {
          a0 += h[k + 0] * __ldg(&Hj[(k + 0) * V]);
          a1 += h[k + 1] * __ldg(&Hj[(k + 1) * V]);
          a2 += h[k + 2] * __ldg(&Hj[(k + 2) * V]);
          a3 += h[k + 3] * __ldg(&Hj[(k + 3) * V]);
        }
        for (; k < ke; ++k) a0 += h[k] * __ldg(&Hj[k * V]);
        acc = (a0 + a1) + (a2 + a3);
      }
      if (q < G && lane < V) part[q][lane] = acc;
      __syncthreads();
      if (tid < V) {
        float sacc = head_b[tid];
        #pragma unroll
        for (int qq = 0; qq < G; ++qq) sacc += part[qq][tid];
        out[((long long)b * T + t) * V + tid] = sacc;
      }
      __syncthreads();
    }
  }
}
""" % dict(D=D, M=M, INNER=INNER, NWSQ=nwsq, L=L, G=G, CHUNK=CHUNK)


def mb_src(D, M, INNER):
    rp = (D + P - 1) // P
    return r"""
#define D %(D)d
#define V 256
#define M %(M)d
#define INNER %(INNER)d
#define P 16
#define RP %(RP)d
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
    while (*(volatile int*)&bar[1] < gen) { }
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
  float* Wsh = smem;
  float* Hsh = Wsh + M * RP * D;
  float* gsh = Hsh + HP * D;
  float* zloc = gsh + D;
  float* hloc = zloc + RP;
  for (int idx = tid; idx < M * RP * D; idx += blockDim.x) {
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
    for (int i = 0; i < INNER; ++i) {
      int m = i %% M;
      for (int j = tid; j < D; j += blockDim.x) hloc[j] = __ldcg(&h_glob[j]);
      __syncthreads();
      float bit = (i > 0) ? (hloc[12] - hloc[13]) * 0.7071067811865476f : 0.0f;
      for (int r = warp; r < RP; r += 8) {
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
      if (tid == 0) psq[p] = sq;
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
""" % dict(D=D, M=M, INNER=INNER, RP=rp)


def mb_shmem_bytes(D, M):
    rp = (D + P - 1) // P
    return (M * rp * D + HP * D + D + rp + D) * 4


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


class DriverV6:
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

    def add(self, name, ptx, symbol=None, max_dyn_shared=0):
        buf = ctypes.create_string_buffer(ptx)
        self._bufs.append(buf)
        mod = ctypes.c_void_p()
        r = self.lib.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p))
        if r != 0:
            raise RuntimeError(f"cuModuleLoadData {r}")
        fn = ctypes.c_void_p()
        sym = (symbol or name).encode()
        r = self.lib.cuModuleGetFunction(ctypes.byref(fn), mod, sym)
        if r != 0:
            raise RuntimeError(f"cuModuleGetFunction {r}")
        if max_dyn_shared:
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
    tf = TFTeacher(256, d=384, heads=6, layers=2, ff=1024, ctx=64).to(device)
    tf.eval()
    drv = DriverV6()
    stream = torch.cuda.current_stream().cuda_stream
    T = 64
    res = {
        "study": "inference_speed_mm_kernel_v6",
        "device": str(device),
        "random_weights": True,
        "tf_params": tf.params(),
        "tf_mac_per_token": 2949120,
        "models": {},
    }
    for model_name, cfg in MODELS.items():
        Dm, Mm, Im = cfg["D"], cfg["M"], cfg["INNER"]
        sb_name = f"sb_{model_name}"
        mb_name = f"mb_{model_name}"
        shmem = mb_shmem_bytes(Dm, Mm)
        drv.add(sb_name, compile_ptx(sb_src(Dm, Mm, Im)), symbol="mm_forward_sb")
        drv.add(mb_name, compile_ptx(mb_src(Dm, Mm, Im)), symbol="mm_forward_mb",
                max_dyn_shared=shmem)
        torch.manual_seed(0)
        model = MultiMatrixStepLM(256, D=Dm, n_mats=cfg["n_mats"], inner_steps=cfg["inner"],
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
            ref2 = model(tok2)
            ref64 = model(tok64)
        o2 = torch.empty_like(ref2)
        o64 = torch.empty_like(ref64)
        drv.launch(sb_name, 2, 1024, [tok2, E2, Wt, gamma, headWt, head_b, o2], [8], stream)
        torch.cuda.synchronize()
        diff_sb = float((o2 - ref2).abs().max())
        o64.zero_()
        drv.launch(sb_name, 1, 1024, [tok64, E2, Wt, gamma, headWt, head_b, o64], [64], stream)
        torch.cuda.synchronize()
        diff_sb64 = float((o64 - ref64).abs().max())

        bar = torch.zeros(2, dtype=torch.int32, device=device)
        h_glob = torch.zeros(Dm, dtype=torch.float32, device=device)
        psq = torch.zeros(P, dtype=torch.float32, device=device)
        bar_base = 0
        barriers_per_tok = 2 * Im + 2

        def run_mb_factory(tok_t, out_t, Tval):
            def fn():
                nonlocal bar_base
                drv.launch(mb_name, P, 256,
                           [tok_t, E2, W, gamma, headW, head_b, out_t, bar, h_glob, psq],
                           [Tval, bar_base], stream, shmem=shmem)
                bar_base += barriers_per_tok * Tval
            return fn

        with torch.no_grad():
            ref1 = model(tok1)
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
                "mm_v6_sb_kernel": run_sb,
                "tf_eager": lambda: tf(tok),
            }
            if batch == 1:
                methods["mm_v6_mb_kernel"] = run_mb_factory(tok, out, T)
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
            mres[f"batch{batch}_seq{T}"] = stats
            print(f"=== {model_name} batch{batch} seq{T} ===", flush=True)
            for name, st in sorted(stats.items(), key=lambda kv: kv[1]["median_seconds"]):
                print(f"{name:18s} min={st['min_seconds']*1000:7.3f}ms med={st['median_seconds']*1000:7.3f}ms "
                      f"speedup_min={st['speedup_vs_tf_eager_min']:.3f}x "
                      f"speedup_med={st['speedup_vs_tf_eager_median']:.3f}x", flush=True)
        res["models"][model_name] = mres
        print(f"{model_name} diff sb={diff_sb:.2e}/{diff_sb64:.2e} mb={diff_mb:.2e}/{diff_mb64:.2e}", flush=True)
    res["limits"] = ("Random initial weights; full T=64 forward without KV cache for TF; "
                     "precomputed linear embedding product E2 (mathematically equivalent); "
                     "interleaved rounds; min/median across rounds because shared GPU has "
                     "transient external load. Directional benchmark, not equal-quality "
                     "trained inference.")
    (RESULTS / "inference_speed_mm_kernel_v6.json").write_text(
        json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
