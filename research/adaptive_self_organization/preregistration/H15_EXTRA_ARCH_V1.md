# H15/R16/R17 extra-architecture baseline pilot v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered pilot. Bounded new learning attempts **12** (4 models × 3 fresh
seeds); ledger 1,478 -> **1,490/2,000** (remaining 510).

## Scope

Add two minimal untuned recurrence baselines to the H15 comparison set on one
fresh synthetic polynomial task: a tiny selective diagonal SSM (Mamba/S6-like
but not a full Mamba implementation) and a tiny RWKV-style gated-decay
recurrence (not a full RWKV implementation). Compare against ARC_N14 matched
and ARC_N28 descriptively. Not a broad architecture, scaling-law, language, or
final-target study.

## Frozen design

- Fresh data seed `2026124700`; model seeds `2026124701..4703`; task
  `[0.5u²,0.5uv,0.5u³]`; horizon6; 2048/512/2048 train/val/test; batch32,
  6000 updates, clip1.0, gate NMSE<=0.01, CPU single thread.
- Models (4×3=12):
  - `ARC_N14` (K1 A2 width14 lr0.001); `ARC_N28` (width28 lr0.001);
  - `SELECTIVE_SSM_D16`: raw (u,v) repeated at each of 6 steps; per step
    `u_t = SiLU(Linear(2,1? no: 2→16)(x))`, `g_t = exp(-softplus(Linear(2→16)(x)))`,
    `h_t = g_t ⊙ h_{t-1} + (1-g_t) ⊙ u_t`, `h_0=0`; scalar `Linear(16→1)`
    readout at steps 2,4,6; Adam lr 0.003; d=16. Analytic MAC/ex =
    `horizon*(4*d + 3*d) + 3*d = 720` (input/dt linear projections 2d each +
    3 elementwise state ops + readout at 3 steps).
  - `RWKV_STYLE_D16`: raw repeated 6 steps; per step
    `k_t = sigmoid(Linear(2→16)(x))`, `v_t = SiLU(Linear(2→16)(x))`,
    per-channel decay `d = sigmoid(parameter(16))`,
    `h_t = d ⊙ h_{t-1} + k_t ⊙ v_t`, `h_0=0`; scalar `Linear(16→1)`
    readout at steps 2,4,6; Adam lr 0.003. Analytic MAC/ex =
    `horizon*(4*d + 3*d) + 3*d = 720`.
- Pre-run manifest hashes preregistration, config, scripts and fresh dataset;
  validation every 500; save checkpoints/records externally; archive manifest
  hashes all files.
- **Verdicts (pre-registered):** for each baseline B in
  {SELECTIVE_SSM_D16, RWKV_STYLE_D16}, matched comparison ARC_N14 vs B:
  `H15_<TAG>_ARC_QUALITY_SUPPORTED` iff ARC_N14 final test pass count >= B
  pass count AND ARC_N14 median final mean test NMSE <= B median;
  `H15_<TAG>_ARC_PARAM_MAC_EFFICIENCY_SUPPORTED` iff quality supported AND ARC
  params <= B params AND ARC analytic MAC/ex <= B analytic MAC/ex;
  otherwise NOT_SUPPORTED, with TAG `SSM` or `RWKV`.
  Overall `H15_EXTRA_ARCH_ARC_QUALITY_SUPPORTED` iff both quality verdicts
  supported; `H15_EXTRA_ARCH_PARAM_MAC_EFFICIENCY_SUPPORTED` iff both
  param/MAC verdicts supported; else NOT_SUPPORTED. Report ARC_N28 and R17
  cross-width ratio descriptively. No threshold changes after results.

## Limits

One synthetic task, 3 fresh seeds, two minimal untuned 16-unit recurrence
baselines (not full Mamba/RWKV blocks; no conv/MLP/chunking), ARC widths 14/28
only, CPU timing NumPy-vs-PyTorch confounded; no Transformer/LSTM/GRU fresh
comparison, language, GPU/FLOP matching or broad H15/R16/R17/final-target
claim. Positive result is only narrow against these two specific minimal
baselines; negative result does not rule out tuned/larger architectures.
Remaining 510/2000 attempts.

## Artifacts

`src/h15_extra_models.py`, `src/h15x_freeze.py`, `src/h15x_runner.py`,
`src/h15x_archive_manifest.py`, `src/h15x_verify.py`,
config `configs/h15_extra_arch_v1.json`,
`experiments/h15_extra_arch_v1/`, `reports/H15_EXTRA_ARCH_V1.md`.
