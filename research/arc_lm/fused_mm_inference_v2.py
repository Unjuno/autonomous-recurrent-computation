"""Fused inference kernels v2: 8-block-per-sequence grid-barrier kernel for batch1.

Uses NVRTC + CUDA Driver API via ctypes (PyTorch bundled nvrtc64_120_0.dll).
- mm_forward_mb: P=8 blocks per sequence, each owns 30 of the 240 rows; blocks
  synchronize per inner step via a software global barrier (all 8 blocks are
  co-resident on the 48-SM GPU). Batch=1 only.
- mm_forward: single-block 1024-thread kernel for batch>1 (from v1).
Verifies both against PyTorch model output; benchmarks vs TF d384 eager.
"""
from __future__ import annotations
import ctypes
import json
import os
import time
from pathlib import Path
import torch

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from arc_lm_v1 import TFTeacher

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
TORCH_LIB = Path(torch.__file__).resolve().parent / "lib"

MB_SRC = r"""
#define D 240
#define V 256
#define P 8
#define R 30
#define VPB 32
#define GBAR() do { \
  if (tid == 0) { \
    __threadfence(); \
    int _a = atomicAdd(&bar[0], 1); \
    if (_a == P - 1) { \
      bar[0] = 0; \
      __threadfence(); \
      atomicAdd(&bar[1], 1); \
    } \
    int _tgt = gen + 1; \
    while (*(volatile int*)&bar[1] < _tgt) { __nanosleep(64); } \
    gen = _tgt; \
    __threadfence(); \
  } \
  __syncthreads(); \
} while (0)

extern "C" __global__ void mm_forward_mb(const long long* tokens, const float* emb,
    const float* Wt, const float* gamma, const float* headWt, const float* head_b,
    float* out, int* bar, float* h_glob, float* psq, int T) {
  int p = blockIdx.x;
  int tid = threadIdx.x;
  int kg = tid >> 5;
  int lane = tid & 31;
  int gen = 0;
  __shared__ float h_s[D];
  __shared__ float g[D];
  __shared__ float part[8][32];
  __shared__ float red[8];
  if (tid < D) g[tid] = gamma[tid];
  if (p == 0 && tid < D) h_glob[tid] = 0.0f;
  for (int t = 0; t < T; ++t) {
    long long id = tokens[t];
    if (p == 0 && tid < D) h_glob[tid] += emb[id * D + tid];
    GBAR();
    if (tid < D) h_s[tid] = h_glob[tid];
    __syncthreads();
    float bit = 0.0f;
    for (int i = 0; i < 3; ++i) {
      int m = i % 3;
      const float* Wm = Wt + (long long)m * D * D;
      float acc = 0.0f;
      if (lane < R) {
        int j = p * R + lane;
        for (int k = kg; k < D; k += 8) {
          acc += h_s[k] * __ldg(&Wm[k * D + j]);
        }
      }
      part[kg][lane] = acc;
      __syncthreads();
      float zval = 0.0f;
      if (tid < R) {
        int j = p * R + tid;
        #pragma unroll
        for (int q = 0; q < 8; ++q) zval += part[q][tid];
        if (j == 0) zval += bit;
      }
      float sq = (tid < R) ? zval * zval : 0.0f;
      sq += __shfl_down_sync(0xffffffffu, sq, 16);
      sq += __shfl_down_sync(0xffffffffu, sq, 8);
      sq += __shfl_down_sync(0xffffffffu, sq, 4);
      sq += __shfl_down_sync(0xffffffffu, sq, 2);
      sq += __shfl_down_sync(0xffffffffu, sq, 1);
      if (lane == 0) red[kg] = sq;
      __syncthreads();
      if (tid == 0) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += red[w];
        psq[p] = s;
      }
      GBAR();
      float total = 0.0f;
      #pragma unroll
      for (int q = 0; q < P; ++q) total += psq[q];
      float inv = rsqrtf(total * (1.0f / 240.0f) + 1e-5f);
      if (tid < R) {
        int j = p * R + tid;
        float zn = zval * inv * g[j];
        h_glob[j] = 0.5f * zn * (1.0f + erff(zn * 0.7071067811865476f));
      }
      GBAR();
      bit = (h_glob[12] - h_glob[13]) * 0.7071067811865476f;
      if (tid < D) h_s[tid] = h_glob[tid];
      __syncthreads();
    }
    {
      int jout = p * VPB + lane;
      const float* Ho = headWt + jout;
      float acc = 0.0f;
      for (int k = kg; k < D; k += 8) acc += h_s[k] * __ldg(&Ho[k * V]);
      part[kg][lane] = acc;
      __syncthreads();
      if (tid < VPB) {
        float a = 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) a += part[q][tid];
        out[(long long)t * V + p * VPB + tid] = head_b[p * VPB + tid] + a;
      }
    }
    GBAR();
  }
}
"""

SB_SRC = r"""
#define D 240
#define V 256
extern "C" __global__ void mm_forward(const long long* tokens, const float* emb,
    const float* Wt, const float* gamma, const float* headWt, const float* head_b,
    float* out, int T) {
  int b = blockIdx.x;
  int tid = threadIdx.x;
  int q = tid >> 8;
  int j = tid & 255;
  int k0 = q * 60;
  __shared__ float h[256];
  __shared__ float g[D];
  __shared__ float part[4][256];
  __shared__ float red[32];
  __shared__ float inv_sh;
  __shared__ float bit_sh;
  if (tid < D) { h[tid] = 0.0f; g[tid] = gamma[tid]; }
  __syncthreads();
  const long long* tok = tokens + (long long)b * T;
  for (int t = 0; t < T; ++t) {
    long long id = tok[t];
    if (tid < D) h[tid] += emb[id * D + tid];
    __syncthreads();
    float bit = 0.0f;
    for (int i = 0; i < 3; ++i) {
      int m = i % 3;
      float zsum = 0.0f;
      if (j < D) {
        const float* Wm = Wt + (long long)m * D * D;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        int ke = k0 + 60;
        for (int k = k0; k < ke; k += 4) {
          a0 += h[k + 0] * __ldg(&Wm[(k + 0) * D + j]);
          a1 += h[k + 1] * __ldg(&Wm[(k + 1) * D + j]);
          a2 += h[k + 2] * __ldg(&Wm[(k + 2) * D + j]);
          a3 += h[k + 3] * __ldg(&Wm[(k + 3) * D + j]);
        }
        zsum = (a0 + a1) + (a2 + a3);
      }
      part[q][j] = zsum;
      __syncthreads();
      float zval = 0.0f;
      if (tid < D) {
        zval = (part[0][tid] + part[1][tid]) + (part[2][tid] + part[3][tid]);
        if (tid == 0) zval += bit;
      }
      float sq = (tid < D) ? zval * zval : 0.0f;
      sq += __shfl_down_sync(0xffffffffu, sq, 16);
      sq += __shfl_down_sync(0xffffffffu, sq, 8);
      sq += __shfl_down_sync(0xffffffffu, sq, 4);
      sq += __shfl_down_sync(0xffffffffu, sq, 2);
      sq += __shfl_down_sync(0xffffffffu, sq, 1);
      if ((tid & 31) == 0) red[tid >> 5] = sq;
      __syncthreads();
      if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += red[w];
        inv_sh = rsqrtf(s * (1.0f / 240.0f) + 1e-5f);
      }
      __syncthreads();
      if (tid < D) {
        float zn = zval * inv_sh * g[tid];
        h[tid] = 0.5f * zn * (1.0f + erff(zn * 0.7071067811865476f));
      }
      __syncthreads();
      if (tid == 0) bit_sh = (h[12] - h[13]) * 0.7071067811865476f;
      __syncthreads();
      bit = bit_sh;
    }
    {
      const float* Ho = headWt + j;
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
      int ke = k0 + 60;
      for (int k = k0; k < ke; k += 4) {
        a0 += h[k + 0] * __ldg(&Ho[(k + 0) * V]);
        a1 += h[k + 1] * __ldg(&Ho[(k + 1) * V]);
        a2 += h[k + 2] * __ldg(&Ho[(k + 2) * V]);
        a3 += h[k + 3] * __ldg(&Ho[(k + 3) * V]);
      }
      part[q][j] = (a0 + a1) + (a2 + a3);
    }
    __syncthreads();
    if (tid < V) {
      float acc = head_b[tid] + ((part[0][tid] + part[1][tid]) + (part[2][tid] + part[3][tid]));
      out[((long long)b * T + t) * V + tid] = acc;
    }
    __syncthreads();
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


class DriverModule:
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
        self.lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
        self.funcs = {}

    def add(self, name, ptx):
        # keep every module buffer alive separately
        buf = ctypes.create_string_buffer(ptx)
        self.__dict__.setdefault("_bufs", []).append(buf)
        mod = ctypes.c_void_p()
        r = self.lib.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p))
        if r != 0:
            raise RuntimeError(f"cuModuleLoadData {r}")
        fn = ctypes.c_void_p()
        r = self.lib.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode())
        if r != 0:
            raise RuntimeError(f"cuModuleGetFunction {r}")
        self.funcs[name] = fn

    def launch(self, name, grid, block, ptrs, ints, stream):
        """ptrs: list of torch tensors (device pointers), ints: list of python ints."""
        cvals = [ctypes.c_uint64(t.data_ptr()) for t in ptrs] + [ctypes.c_int32(v) for v in ints]
        args = (ctypes.c_void_p * len(cvals))(*[ctypes.addressof(v) for v in cvals])
        r = self.lib.cuLaunchKernel(self.funcs[name], grid, 1, 1, block, 1, 1, 0,
                                    ctypes.c_void_p(stream), args, None)
        if r != 0:
            raise RuntimeError(f"cuLaunchKernel {name} {r}")


def main():
    device = torch.device("cuda")
    torch.cuda.init()
    torch.manual_seed(0)
    model = MultiMatrixStepLM(256, D=240, n_mats=3, inner_steps=3, norm="rms").to(device)
    model.eval()
    W = model.W.detach()
    emb = model.emb.weight.detach().contiguous()
    Wt = W.transpose(1, 2).contiguous()
    gamma = model.gamma.detach().contiguous()
    headWt = model.head.weight.detach().t().contiguous()
    head_b = model.head.bias.detach().contiguous()

    drv = DriverModule()
    drv.add("mm_forward", compile_ptx(SB_SRC))
    drv.add("mm_forward_mb", compile_ptx(MB_SRC))

    # correctness batch1 for multi-block kernel
    tok1 = torch.randint(0, 256, (1, 8), device=device, dtype=torch.long)
    out1 = torch.empty((1, 8, 256), device=device, dtype=torch.float32)
    bar = torch.zeros(2, dtype=torch.int32, device=device)
    hglob = torch.zeros(240, dtype=torch.float32, device=device)
    psq = torch.zeros(8, dtype=torch.float32, device=device)
    stream = torch.cuda.current_stream().cuda_stream
    bar.zero_()
    drv.launch("mm_forward_mb", 8, 256,
               [tok1, emb, Wt, gamma, headWt, head_b, out1, bar, hglob, psq], [8], stream)
    torch.cuda.synchronize()
    with torch.no_grad():
        ref1 = model(tok1)
    diff_mb = float((out1 - ref1).abs().max())

    # correctness batch2 for single-block kernel
    tok2 = torch.randint(0, 256, (2, 8), device=device, dtype=torch.long)
    out2 = torch.empty((2, 8, 256), device=device, dtype=torch.float32)
    drv.launch("mm_forward", 2, 1024,
               [tok2, emb, Wt, gamma, headWt, head_b, out2], [8], stream)
    torch.cuda.synchronize()
    with torch.no_grad():
        ref2 = model(tok2)
    diff_sb = float((out2 - ref2).abs().max())

    torch.manual_seed(0)
    tf = TFTeacher(256, d=384, heads=6, layers=2, ff=1024, ctx=64).to(device)
    tf.eval()
    res = {
        "study": "inference_speed_mm_kernel_v2",
        "device": str(device),
        "random_weights": True,
        "mm_params": sum(p.numel() for p in model.parameters()),
        "mm_mac_per_token": model.mac_per_token(),
        "mb_kernel_max_abs_diff": diff_mb,
        "sb_kernel_max_abs_diff": diff_sb,
    }
    T = 64
    for batch, kname, grid, block in ((1, "mm_forward_mb", 8, 256), (32, "mm_forward", 32, 1024)):
        tok = torch.randint(0, 256, (batch, T), device=device, dtype=torch.long)
        outb = torch.empty((batch, T, 256), device=device, dtype=torch.float32)
        scratch_bar = torch.zeros(2, dtype=torch.int32, device=device)
        scratch_h = torch.zeros(240, dtype=torch.float32, device=device)
        scratch_psq = torch.zeros(8, dtype=torch.float32, device=device)

        def run():
            if kname == "mm_forward_mb":
                scratch_bar.zero_()
                drv.launch(kname, grid, block,
                           [tok, emb, Wt, gamma, headWt, head_b, outb, scratch_bar, scratch_h, scratch_psq],
                           [T], torch.cuda.current_stream().cuda_stream)
            else:
                drv.launch(kname, grid, block,
                           [tok, emb, Wt, gamma, headWt, head_b, outb],
                           [T], torch.cuda.current_stream().cuda_stream)
        for _ in range(10):
            run()
        torch.cuda.synchronize()
        n_it = 100 if batch == 1 else 30
        t0 = time.perf_counter()
        for _ in range(n_it):
            run()
        torch.cuda.synchronize()
        mt = (time.perf_counter() - t0) / n_it
        with torch.no_grad():
            for _ in range(5):
                tf(tok)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_it):
                tf(tok)
            torch.cuda.synchronize()
            tt = (time.perf_counter() - t0) / n_it
        res[f"batch{batch}_seq{T}_mm_kernel_seconds_per_batch"] = mt
        res[f"batch{batch}_seq{T}_tf_eager_seconds_per_batch"] = tt
        res[f"batch{batch}_seq{T}_speedup_mm_kernel_over_tf_eager"] = tt / mt
    res["limits"] = ("Random initial weights; full T=64 forward without KV cache for TF; "
                     "NVRTC/Driver-API fused kernels (batch1: 8 blocks/sequence with software "
                     "grid barrier; batch32: single block/sequence); TF timing PyTorch eager on "
                     "same GPU. Directional benchmark, not equal-quality trained inference.")
    (RESULTS / "inference_speed_mm_kernel_v2.json").write_text(json.dumps(res, indent=2) + "\n",
                                                             encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
