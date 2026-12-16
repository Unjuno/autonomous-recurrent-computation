# H12 inference-cost v1 — zero-learning frozen-checkpoint measurement

Status: **COMPLETE — decision `H12_INFERENCE_COST_NOT_REDUCED`**; independent
verifier v2 **PASS 9/9**. Zero new learning attempts; ARC-AOS ledger remains
**1,244/2000**.

This study measures forward inference cost of existing frozen kernel-v1
checkpoints on frozen test batches. It does not train, modify checkpoints, or
compare against Transformer/Looped Transformer/Mamba/RWKV.

Files:

- [`result.json`](result.json): environment, inputs, counts, decision and limits.
- [`analysis.json`](analysis.json): method summaries, paired seed ratios,
  verdict and width-scaling slopes.
- [`runs.csv`](runs.csv): one row per measured checkpoint (280 rows) with raw
  timing blocks, hashes, recomputed test NMSE and storage/MAC accounting.
- [`h12_manifest.json`](h12_manifest.json): frozen hashes for 11 files
  (preregistration, scripts, result/analysis/runs, attempt1 error, verifier v1
  fail artifact, unchanged `arc/core.py`).
- [`verification.json`](verification.json): independent verifier v2 output;
  [`verification_v1_fail.json`](verification_v1_fail.json) and
  [`h12_manifest_v1_fail.json`](h12_manifest_v1_fail.json) preserve the v1
  verifier failure (missing top-level zero-learning field in `result.json`;
  the field is `0` in `analysis.json`; no measurement or threshold changed).
- [`attempt1_error.txt`](attempt1_error.txt): pre-final attempt stopped on
  omitted A4 exploration widths 18/32 before writing results; mapping fixed
  before the final run.
- Preregistration: [`../../preregistration/H12_INFERENCE_COST_V1.md`](../../preregistration/H12_INFERENCE_COST_V1.md)
- Full report: [`../../reports/H12_INFERENCE_COST_V1.md`](../../reports/H12_INFERENCE_COST_V1.md)

## Question and design

- **Major primary set:** selected cell N56 nonpolynomial, all 5 methods x 20
  seeds = 100 final checkpoints (A0/A1/A2/A3 width 56; A4 matched width 60).
- **Exploration width-scaling set:** all 5 methods x cell widths 14/28/56 x 4
  families x 3 seeds = 180 final checkpoints (A4 actual widths 18/32/60).
- Frozen test split B=2048, horizon 6, fixed readout. A0/A4 use unchanged
  `arc/core.py::rollout`; A1/A2/A3 use unchanged `src/model_kernel_v1.py::forward`.
- Single-thread BLAS env; one warm-up timing block then 5 measured blocks of
  `inner` calls (14:16, 18:16, 28:8, 32:8, 56:6, 60:6); block CPU/wall times
  recorded; per-call/per-example median across blocks.
- Every checkpoint raw SHA256 checked against the frozen kernel-v1 archive
  manifest; every dataset raw SHA256 checked against `kernel_manifest.json`;
  test NMSE independently recomputed and required within `1e-10` of the record.

## Results (major selected cell N56 nonpolynomial, 20 seeds each)

| Method | Width | Test pass | Median test mean NMSE | Median CPU µs/ex | Median wall µs/ex | Dense MAC/ex | Stored entries (W+c) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 (fixed original) | 56 | 0/20 | 0.059847 | 8.901 | 9.384 | 18,816 | 3,136 |
| A1 (one shared spline) | 56 | 20/20 | 0.001783 | 12.716 | 13.335 | 18,816 | 3,144 |
| A2 (per-neuron spline) | 56 | **20/20** | **0.000837** | **12.716** | **12.606** | 18,816 | 3,584 |
| A3 (fixed random spline) | 56 | 0/20 | 0.022017 | 12.716 | 12.971 | 18,816 | 3,584 |
| A4 (fixed matched width) | 60 | 0/20 | 0.057854 | 7.629 | 7.684 | 21,600 | 3,600 |

Paired per-seed CPU ratios (A2 / comparator; frozen rule: cheaper iff median
<1 and >=16/20 seeds <1):

- A2/A0: median **1.4286** (range 1.250–1.667), 0/20 seeds <1 → not cheaper.
- A2/A4: median **1.6667** (range 1.500–1.833), 0/20 seeds <1 → not cheaper.
- A2/A1: median **1.0000** (range 0.833–1.222), 9/20 seeds <1 → not cheaper.
- Wall-time context ratios: A2/A0 median 1.354, A2/A4 1.637, A2/A1 0.946
  (17/20 <1); CPU is the preregistered primary endpoint.

**Decision: `H12_INFERENCE_COST_NOT_REDUCED`.** A2 is slower than fixed A0/A4
and has the same median CPU time as A1; A0/A4/A3 fail the test gate (0/20)
while A2 and A1 pass (20/20), so there is no equal-quality fixed baseline
showing a fixed-model cost advantage; at equal quality (A2 vs A1) there is no
CPU advantage and A2 stores more entries (3,584 vs 3,144).

## Width scaling (exploration medians, CPU µs/example)

| Method | Widths | Median CPU µs/ex | Log-log slope |
|---|---|---:|---:|
| A0 | 14 / 28 / 56 | 1.192 / 2.384 / 6.358 | 1.2075 |
| A1 | 14 / 28 / 56 | 1.907 / 4.768 / 11.444 | 1.2925 |
| A2 | 14 / 28 / 56 | 1.907 / 4.768 / 10.173 | 1.2075 |
| A3 | 14 / 28 / 56 | 2.146 / 4.768 / 11.444 | 1.2075 |
| A4 | 18 / 32 / 60 | 1.669 / 3.815 / 7.629 | 1.2599 |

## Limits

One machine/backend (Python/NumPy FP64 CPU), one batch size (2048), frozen
kernel-v1 checkpoints only; no GPU/compiled timing, no Transformer/Looped
Transformer/Mamba/RWKV baseline, no training; analytic dense MACs exclude
activation/spline evaluation; timing has OS tick quantization (mitigated by
block medians). This is a **negative result for inference-cost reduction of
the frozen K1 adaptive implementation**, not a universal refutation of H12/R13
and not evidence for any final target (1/10 parameters/MACs, 3x speed).

## Reproduction

```powershell
python research\adaptive_self_organization\src\h12_inference_cost.py
python research\adaptive_self_organization\src\h12_manifest.py
python research\adaptive_self_organization\src\h12_inference_cost_verify_v2.py
```
