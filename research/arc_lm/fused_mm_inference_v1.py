"""NVRTC/Driver-API fused inference kernel for the K3_M3_D240 multi-matrix step-LM.

Compiles a CUDA C forward kernel at runtime using PyTorch's bundled nvrtc64 DLL
(via ctypes), loads the PTX with the CUDA driver API, verifies it against the
PyTorch model output, then benchmarks GPU full-forward latency (batch1/32, seq64)
against the TF bytes d384 model. Derived-architecture inference optimization only.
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

CUDA_SRC = r"""
#define D 240
#define V 256
// 1024 threads: 4 groups of 256 lanes (q = tid>>8, lane = tid&255).
// Each group accumulates 60 of the 240 reduction terms; partial sums are
// combined in shared memory. Gives 32 active warps on the single SM per sequence.
extern "C" __global__ void mm_forward(const long long* tokens, const float* emb,
                                      const float* Wt, const float* gamma,
                                      const float* headWt, const float* head_b,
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
      float zsum = 0.0f;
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


class NVRTC:
    def __init__(self):
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(TORCH_LIB))
        self.lib = ctypes.CDLL(str(TORCH_LIB / "nvrtc64_120_0.dll"))
        self.lib.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        self.lib.nvrtcCreateProgram.restype = ctypes.c_int
        self.lib.nvrtcCompileProgram.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        self.lib.nvrtcCompileProgram.restype = ctypes.c_int
        self.lib.nvrtcGetProgramLogSize.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        self.lib.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.lib.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        self.lib.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]

    def compile(self, src: str, arch: str = "compute_86"):
        prog = ctypes.c_void_p()
        res = self.lib.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"mm.c", 0,
                                          None, None)
        if res != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed {res}")
        opts = [f"--gpu-architecture={arch}"]
        arr = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
        res = self.lib.nvrtcCompileProgram(prog, len(opts), arr)
        log_len = ctypes.c_size_t()
        self.lib.nvrtcGetProgramLogSize(prog, ctypes.byref(log_len))
        log = ctypes.create_string_buffer(log_len.value + 1)
        if log_len.value:
            self.lib.nvrtcGetProgramLog(prog, log)
        if res != 0:
            raise RuntimeError(f"nvrtcCompileProgram failed {res}: {log.value.decode(errors='replace')}")
        ptx_len = ctypes.c_size_t()
        self.lib.nvrtcGetPTXSize(prog, ctypes.byref(ptx_len))
        ptx = ctypes.create_string_buffer(ptx_len.value)
        self.lib.nvrtcGetPTX(prog, ptx)
        return ptx.raw


class Driver:
    def __init__(self, ptx: bytes):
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
        self.ptx = ctypes.create_string_buffer(ptx)
        self.module = ctypes.c_void_p()
        self.lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        r = self.lib.cuModuleLoadData(ctypes.byref(self.module), ctypes.cast(self.ptx, ctypes.c_void_p))
        if r != 0:
            raise RuntimeError(f"cuModuleLoadData failed {r}")
        self.func = ctypes.c_void_p()
        self.lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                                 ctypes.c_void_p, ctypes.c_char_p]
        r = self.lib.cuModuleGetFunction(ctypes.byref(self.func), self.module, b"mm_forward")
        if r != 0:
            raise RuntimeError(f"cuModuleGetFunction failed {r}")
        self.lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
        self.lib.cuLaunchKernel.restype = ctypes.c_int

    def launch(self, tokens, emb, Wt, gamma, headWt, head_b, out, T, stream=0):
        ptrs = [ctypes.c_uint64(tokens.data_ptr()), ctypes.c_uint64(emb.data_ptr()),
                ctypes.c_uint64(Wt.data_ptr()), ctypes.c_uint64(gamma.data_ptr()),
                ctypes.c_uint64(headWt.data_ptr()), ctypes.c_uint64(head_b.data_ptr()),
                ctypes.c_uint64(out.data_ptr()), ctypes.c_int32(T)]
        args = (ctypes.c_void_p * len(ptrs))(*[ctypes.addressof(p) for p in ptrs])
        B = tokens.shape[0]
        r = self.lib.cuLaunchKernel(self.func, B, 1, 1, 1024, 1, 1, 0,
                                    ctypes.c_void_p(stream), args, None)
        if r != 0:
            raise RuntimeError(f"cuLaunchKernel failed {r}")


def make_buffers(model):
    W = model.W.detach()
    emb = model.emb.weight.detach().contiguous()
    Wt = W.transpose(1, 2).contiguous()
    gamma = model.gamma.detach().contiguous()
    headWt = model.head.weight.detach().t().contiguous()  # (D, V)
    head_b = model.head.bias.detach().contiguous()
    return emb, Wt, gamma, headWt, head_b


def main():
    device = torch.device("cuda")
    torch.cuda.init()
    torch.manual_seed(0)
    model = MultiMatrixStepLM(256, D=240, n_mats=3, inner_steps=3, norm="rms").to(device)
    model.eval()
    emb, Wt, gamma, headWt, head_b = make_buffers(model)

    ptx = NVRTC().compile(CUDA_SRC, arch="compute_86")
    drv = Driver(ptx)

    # correctness check
    tokens = torch.randint(0, 256, (2, 8), device=device, dtype=torch.long)
    out = torch.empty((2, 8, 256), device=device, dtype=torch.float32)
    drv.launch(tokens, emb, Wt, gamma, headWt, head_b, out, 8,
               stream=torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    with torch.no_grad():
        ref = model(tokens)
    max_diff = float((out - ref).abs().max())

    # benchmark kernel + TF torch eager for batch 1 and 32, seq 64
    res = {
        "study": "inference_speed_mm_kernel_v1",
        "device": str(device),
        "random_weights": True,
        "mm_params": sum(p.numel() for p in model.parameters()),
        "mm_mac_per_token": model.mac_per_token(),
        "kernel_correctness_max_abs_diff": max_diff,
    }
    torch.manual_seed(0)
    tf = TFTeacher(256, d=384, heads=6, layers=2, ff=1024, ctx=64).to(device)
    tf.eval()
    for batch in (1, 32):
        T = 64
        tok = torch.randint(0, 256, (batch, T), device=device, dtype=torch.long)
        outb = torch.empty((batch, T, 256), device=device, dtype=torch.float32)
        stream = torch.cuda.current_stream().cuda_stream
        n_it = 100 if batch == 1 else 30
        for _ in range(10):
            drv.launch(tok, emb, Wt, gamma, headWt, head_b, outb, T, stream=stream)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_it):
            drv.launch(tok, emb, Wt, gamma, headWt, head_b, outb, T, stream=stream)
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
                     "NVRTC/Driver-API fused single-block-per-sequence CUDA kernel for the derived "
                     "K3_M3_D240 model; TF timing uses PyTorch eager on the same GPU. Directional "
                     "benchmark, not equal-quality trained inference.")
    (RESULTS / "inference_speed_mm_kernel_v1.json").write_text(json.dumps(res, indent=2) + "\n",
                                                              encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
