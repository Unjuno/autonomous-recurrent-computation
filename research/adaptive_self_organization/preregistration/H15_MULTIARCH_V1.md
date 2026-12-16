# H15/R16/R17 tuned multi-architecture scaling v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered pilot. Bounded new learning attempts **12** (4 models × 3 fresh
seeds); ledger 1,385 -> **1,397/2,000** (remaining 603).

## Scope

Matched-width/multi-seed comparison of ARC vs minimal Looped Transformer at
widths 14 and 28, using prior validation-selected learning rates (ARC lr
0.001 as in all ARC studies; Looped TF lr 0.003 chosen by validation in
h15_tuned_tf_pilot_v1). One fresh synthetic polynomial task, CPU single thread.
Not a Transformer/Mamba/RWKV/RNN sweep or language study.

## Frozen design

- Fresh data seed `2026123900`; model seeds `2026123901..3903`; task
  `[0.5u²,0.5uv,0.5u³]` active times 2/4/6; 2048/512/2048 train/val/test;
  batch32, 6000 updates, clip1.0, gate NMSE<=0.01, CPU single thread.
- Models: `ARC_N14` (width14, lr0.001, K1 A2 fixed phi? K1 A2 kernel as prior
  H15 studies: uses `model_kernel_v1`), `ARC_N28` (width28, lr0.001),
  `LOOPED_TF_N14_D4` (N14 d_model4 mlp8 lr0.003), `LOOPED_TF_N28_D8`
  (N28 d_model8 mlp16 lr0.003); 4×3=12 runs; pre-run manifest hashes scripts/
  config/dataset; checkpoints/records external with archive manifest hashes.
- Evaluations: final validation/test NMSE, pass all-output<=0.01, params,
  analytic dense MAC/ex, CPU/wall; validation every 500.
- **Decision:** per width pair (14: ARC_N14 vs TF_N14_D4; 28: ARC_N28 vs
  TF_N28_D8) quality dominance = ARC test pass count >= TF pass count AND ARC
  median final mean test NMSE <= TF median. `H15_MULTIARCH_QUALITY_SUPPORTED`
  iff both width pairs dominate; else NOT_SUPPORTED.
  `H15_MULTIARCH_PARAM_MAC_EFFICIENCY_SUPPORTED` iff both width pairs dominate
  AND ARC params <= TF params AND ARC analytic MAC/ex <= TF MAC/ex for both
  widths; else NOT_SUPPORTED. Report cross-width ratios descriptively for R17;
  no scaling-law claim from 2 widths/3 seeds; no threshold changes.

## Limits

One task, 2 widths, 3 fresh seeds, 6000 updates, CPU single thread, minimal
Looped TF backbone (no architecture/depth tuning, no Transformer/Mamba/RWKV/RNN,
no language, no GPU/FLOP matching); CPU timing NumPy-vs-PyTorch confounded.
No broad H15/R16/R17 superiority or final-target claim; any follow-up new
preregistered version within remaining 603/2,000 attempts.

## Artifacts

`src/h15ma_freeze.py`, `src/h15ma_runner.py`, `src/h15ma_archive_manifest.py`,
`src/h15ma_verify.py`, config `configs/h15_multiarch_v1.json`,
`experiments/h15_multiarch_v1/`, `reports/H15_MULTIARCH_V1.md`.
