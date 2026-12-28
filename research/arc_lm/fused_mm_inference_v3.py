"""Fused inference kernel v3: row-major float4-vectorized single-block kernel.

Reuses NVRTC/Driver from fused_mm_inference_v1; stores W/head row-major so each
thread reads 15 aligned float4 vectors per group (60 k values) for its output
row, with shared-memory h broadcast. Verifies correctness vs PyTorch and
benchmarks batch1/32 vs TF d384 eager (random weights).
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import torch

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from arc_lm_v1 import TFTeacher
from fused_mm_inference_v1 import NVRTC, Driver

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

SRC = r"""
#define D 240
#define V 256
extern "C" __global__ void mm_forward(const long long* tokens, const float* emb,
    const float* Wrow, const float* gamma, const float* headW, const float* head_b,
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
        const float* row = Wrow + ((long long)m * D + j) * D + k0;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        #pragma unroll
        for (int u = 0; u < 15; ++u) {
          float4 w = *reinterpret_cast<const float4*>(row + u * 4);
          int k = k0 + u * 4;
          a0 += h[k + 0] * w.x;
          a1 += h[k + 1] * w.y;
          a2 += h[k + 2] * w.z;
          a3 += h[k + 3] * w.w;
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
      const float* row = headW + (long long)j * D + k0;
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
      #pragma unroll
      for (int u = 0; u < 15; ++u) {
        float4 w = *reinterpret_cast<const float4*>(row + u * 4);
        int k = k0 + u * 4;
        a0 += h[k + 0] * w.x;
        a1 += h[k + 1] * w.y;
        a2 += h[k + 2] * w.z;
        a3 += h[k + 3] * w.w;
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


def main():
    device = torch.device("cuda")
    torch.cuda.init()
    torch.manual_seed(0)
    model = MultiMatrixStepLM(256, D=240, n_mats=3, inner_steps=3, norm="rms").to(device)
    model.eval()
    emb = model.emb.weight.detach().contiguous()
    Wrow = model.W.detach().contiguous()  # (mats, D, D) row-major
    gamma = model.gamma.detach().contiguous()
    headW = model.head.weight.detach().contiguous()  # (V, D) row-major
    head_b = model.head.bias.detach().contiguous()

    ptx = NVRTC().compile(SRC, arch="compute_86")
    drv = Driver(ptx)
    tok2 = torch.randint(0, 256, (2, 8), device=device, dtype=torch.long)
    out2 = torch.empty((2, 8, 256), device=device, dtype=torch.float32)
    drv.launch(tok2, emb, Wrow, gamma, headW, head_b, out2, 8,
               stream=torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    with torch.no_grad():
        ref2 = model(tok2)
    diff = float((out2 - ref2).abs().max())

    torch.manual_seed(0)
    tf = TFTeacher(256, d=384, heads=6, layers=2, ff=1024, ctx=64).to(device)
    tf.eval()
    res = {"study": "inference_speed_mm_kernel_v3", "device": str(device),
           "random_weights": True, "mm_params": sum(p.numel() for p in model.parameters()),
           "mm_mac_per_token": model.mac_per_token(),
           "kernel_max_abs_diff": diff}
    T = 64
    for batch in (1, 32):
        tok = torch.randint(0, 256, (batch, T), device=device, dtype=torch.long)
        outb = torch.empty((batch, T, 256), device=device, dtype=torch.float32)
        stream = torch.cuda.current_stream().cuda_stream
        for _ in range(10):
            drv.launch(tok, emb, Wrow, gamma, headW, head_b, outb, T, stream=stream)
        torch.cuda.synchronize()
        n_it = 100 if batch == 1 else 30
        t0 = time.perf_counter()
        for _ in range(n_it):
            drv.launch(tok, emb, Wrow, gamma, headW, head_b, outb, T, stream=stream)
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
                     "row-major float4 fused kernel for derived K3_M3_D240; TF PyTorch eager "
                     "same GPU. Directional benchmark, not equal-quality trained inference.")
    (RESULTS / "inference_speed_mm_kernel_v3.json").write_text(json.dumps(res, indent=2) + "\n",
                                                             encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
