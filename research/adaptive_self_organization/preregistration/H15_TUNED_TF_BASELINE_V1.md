# H15/R16 tuned Looped-Transformer baseline pilot v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered pilot. Bounded new learning attempts: **9** (3 models × 3 fresh
seeds); ledger 1,355 -> **1,364/2,000** (remaining 636).

## Scope

Small validation-tuning pilot for H15/R16: fresh synthetic polynomial task,
fresh seeds, ARC_N14 fixed baseline vs two minimal Looped-Transformer D4
configurations differing only in learning rate (0.001 vs 0.003). Select the TF
configuration by **validation** only, then compare held-out test quality and
parameters with ARC. Not a broad Transformer/Mamba/RWKV/RNN or language study.

## Frozen design

- Fresh data seed `2026123300`; fresh model seeds `2026123301..3303`; task
  `[0.5u²,0.5uv,0.5u³]` at active times 2/4/6; 2048/512/2048
  train/val/test; batch 32, 6,000 updates, clip 1.0, gate NMSE<=0.01, CPU
  single thread.
- Models (3 × 3 seeds = 9 runs):
  - `ARC_N14`: width 14, K1 A2, Adam lr 0.001 (308 params, MAC/ex 1,176).
  - `LOOPED_TF_N14_D4_LR001`: N=14, d=4, mlp=8, Adam lr 0.001 (241 params).
  - `LOOPED_TF_N14_D4_LR003`: same architecture, Adam lr 0.003.
- Pre-run manifest hashes config/prereg/scripts/dataset before training;
  checkpoints/records/archive manifest hashed after training; independent
  verifier replays quality/verdict.

## Frozen decision rules

- Per-run success: status `ok`, final test all-output NMSE <=0.01; validation
  at 500-update intervals.
- Select one TF configuration among the two TF models using **validation
  only**: highest final validation pass count (val all-output <=0.01), tie
  break lower median final validation mean NMSE, then fixed config order
  (LR001 before LR003). No test data used for selection.
- `H15_TUNED_ARC_PARAM_EFFICIENT_SUPPORTED` iff ARC_N14 final test pass count
  >= selected TF pass count AND ARC median final mean test NMSE <= selected TF
  median AND ARC stored trainable parameter count <= selected TF parameter
  count; otherwise `H15_TUNED_ARC_PARAM_EFFICIENT_NOT_SUPPORTED`.
- Report all models, both TF learning rates, validation/test, params, analytic
  MAC/ex, CPU/wall; no threshold changes.

## Limits

One synthetic task, 3 fresh seeds, 6,000 updates, one CPU thread, two TF LR
values only (no architecture/depth/dropout tuning); minimal untuned backbone;
CPU timing NumPy-vs-PyTorch confounded; no language/Mamba/RWKV/RNN/GPU/FLOP
matching or broad H15/R16 superiority claim. Any follow-up is a new
preregistered version within remaining 636/2,000 attempts.

## Artifacts

- `src/h15_tuned_freeze.py`, `src/h15_tuned_runner.py`,
  `src/h15_tuned_archive_manifest.py`, `src/h15_tuned_verify.py`,
  config `configs/h15_tuned_tf_v1.json`,
  `experiments/h15_tuned_tf_pilot_v1/`, report `reports/H15_TUNED_TF_PILOT_V1.md`.
