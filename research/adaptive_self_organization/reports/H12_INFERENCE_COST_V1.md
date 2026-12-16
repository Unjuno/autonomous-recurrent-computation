# H12/R13 inference-cost v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Preregistration:
[`../preregistration/H12_INFERENCE_COST_V1.md`](../preregistration/H12_INFERENCE_COST_V1.md);
experiment index:
[`../experiments/h12_inference_cost_v1/README.md`](../experiments/h12_inference_cost_v1/README.md);
ledger: [`../HYPOTHESIS_LEDGER.md`](../HYPOTHESIS_LEDGER.md).

## Verdict

**COMPLETE — `H12_INFERENCE_COST_NOT_REDUCED`** (predeclared rule; independent
verifier v2 **PASS 9/9**). Zero new learning attempts; ledger remains
**1,244/2000**.

Using 280 existing frozen kernel-v1 checkpoints (100 major selected cell + 180
exploration width-scaling) on frozen test batches, the per-neuron adaptive K1
model A2 has **higher** measured forward CPU cost than fixed-activation A0/A4
and equal median CPU cost to the single-shared-row adaptive A1; analytic dense
MACs are identical across A0–A3 at the same width. The preregistered verdict
rule was not met.

## Results

### Major selected cell N56 nonpolynomial (20 seeds per method)

| Method | Width | Test pass | Median test mean NMSE | Median CPU µs/ex | Median wall µs/ex | Dense MAC/ex | Stored entries |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 fixed original | 56 | 0/20 | 0.059847 | 8.901 | 9.384 | 18,816 | 3,136 |
| A1 one shared spline | 56 | 20/20 | 0.001783 | 12.716 | 13.335 | 18,816 | 3,144 |
| A2 per-neuron spline | 56 | **20/20** | **0.000837** | **12.716** | **12.606** | 18,816 | 3,584 |
| A3 fixed random spline | 56 | 0/20 | 0.022017 | 12.716 | 12.971 | 18,816 | 3,584 |
| A4 fixed matched width | 60 | 0/20 | 0.057854 | 7.629 | 7.684 | 21,600 | 3,600 |

Paired per-seed CPU ratios (A2 / comparator):

- A2/A0: median **1.4286**, range 1.2500–1.6667, 0/20 seeds <1 → not cheaper.
- A2/A4: median **1.6667**, range 1.5000–1.8333, 0/20 seeds <1 → not cheaper.
- A2/A1: median **1.0000**, range 0.8333–1.2222, 9/20 seeds <1 → not cheaper.
- Wall-time context: A2/A0 median 1.3541 (0/20 <1), A2/A4 1.6371 (0/20 <1),
  A2/A1 0.9458 (17/20 <1). CPU was the preregistered primary endpoint.

Quality context is essential: A2 and A1 pass the held-out test gate 20/20
while A0, A3 and A4 fail 0/20. A2 is slower than the fixed models, which do
not meet quality; against the equal-quality same-width A1, CPU median is tied
(ratio 1.0) while A2 stores 448 versus 8 adaptive coefficient entries (3,584
vs 3,144 total stored entries). No inference-cost advantage is demonstrated
for A2 on these checkpoints.

### Width scaling (exploration, 180 checkpoints)

| Method | Widths | Median CPU µs/ex | Log-log slope |
|---|---|---:|---:|
| A0 | 14 / 28 / 56 | 1.192 / 2.384 / 6.358 | 1.2075 |
| A1 | 14 / 28 / 56 | 1.907 / 4.768 / 11.444 | 1.2925 |
| A2 | 14 / 28 / 56 | 1.907 / 4.768 / 10.173 | 1.2075 |
| A3 | 14 / 28 / 56 | 2.146 / 4.768 / 11.444 | 1.2075 |
| A4 | 18 / 32 / 60 | 1.669 / 3.815 / 7.629 | 1.2599 |

Measured CPU time grows approximately with width to a power ~1.21–1.29 over
these small widths; adaptive A1/A2/A3 are slower than fixed A0 at every
exploration width. Analytic dense MACs per example are `6*N^2` for all
methods; spline evaluation cost is not in that MAC count but is captured by
measured time. Stored entries are `N^2` for W plus `0`, `8`, or `N*8` for the
activation coefficients (A0/A4, A1, A2/A3 respectively).

## Decision rule and verification

- Preregistered rule: A2 cheaper than comparator iff median paired CPU ratio
  <1.0 and >=16/20 seeds <1.0; `H12_INFERENCE_EFFICIENCY_SHOWN` iff cheaper
  than A0, A4 and A1 and test pass count >= each comparator; otherwise
  `H12_INFERENCE_COST_NOT_REDUCED`. Observed: 0/20, 0/20, 9/20 seeds <1;
  verdict **NOT_REDUCED**.
- Verifier v2 **PASS 9/9**: dataset and 280 checkpoint SHA256 checks against
  frozen manifests; independent test NMSE recomputation for all 280
  checkpoints (max absolute difference `0.0`); timing-median arithmetic from
  recorded blocks; paired ratios and verdict recomputation; analytic
  MAC/storage accounting; width-scaling recomputation; 11-file manifest hash
  check.
- Preserved failures:
  - `attempt1_error.txt`: first measurement attempt stopped with `KeyError: 18`
    on A4 exploration widths 18/32 before writing any result; mapping extended
    before the final run, no metric/rule changed.
  - `verification_v1_fail.json` / `h12_manifest_v1_fail.json`: verifier v1
    failed only because `result.json` lacked a top-level
    `new_learning_attempts` field (the value `0` is present in
    `analysis.json`); verifier v2 checks that field and `result.kind`; all
    measurements and thresholds unchanged.

## Limits and non-claims

- One machine/backend (Python/NumPy FP64 CPU, single-thread BLAS), one batch
  size (2048), frozen kernel-v1 checkpoints only; no GPU/compiled timings and
  no hardware-independent speed claim.
- No Transformer, Looped Transformer, Mamba or RWKV baseline was run; no
  equal-quality Transformer comparison is possible from this study.
- No equal-quality fixed-activation baseline exists at this cell (A0/A4/A3
  fail the test gate), so the slower-A2-vs-fixed comparison is not an
  equal-quality efficiency comparison; at equal quality (A2 vs A1) there is
  no CPU advantage.
- Analytic dense MAC counts exclude activation/spline evaluation; no
  spline-to-polynomial conversion was tested; no training-cost tradeoff was
  studied here (zero new learning; ledger unchanged).
- This negative result applies to inference of the frozen K1 implementation
  on these checkpoints. It does not refute all possible H12/R13 designs; any
  new compression/approximation or architecture must be a new separately
  preregistered version within the remaining 756/2000 run budget. H12's final
  targets (parameters <=1/10, inference MACs <=1/10, measured speed >=3x,
  cumulative computation reuse) remain **NOT_ACHIEVED / NOT_MEASURED**.
- The Phase 2 fusion v1 result (50% fewer activation-shape coefficients,
  48.4% fewer activation-metadata bytes, total W+shape 3,584 -> 3,360) remains
  a parameter/storage result with no inference-speed measurement; this H12
  study adds that inference cost was not reduced by the K1 adaptive
  implementation.

## Reproduction

```powershell
python research\adaptive_self_organization\src\h12_inference_cost.py
python research\adaptive_self_organization\src\h12_manifest.py
python research\adaptive_self_organization\src\h12_inference_cost_verify_v2.py
```
