# H15/R16 tuned Transformer baseline pilot v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered pilot. Bounded new learning attempts **12** (4 models × 3 fresh
seeds); ledger 1,412 -> **1,424/2,000** (remaining 576).

## Scope

Validation-tuned LR pilot for a minimal standard Transformer vs ARC_N14 on one
fresh synthetic polynomial task. Not a broad architecture/scaling study.

## Frozen design

- Fresh data seed `2026124200`; model seeds `2026124201..4203`; task
  `[0.5u²,0.5uv,0.5u³]`; horizon6; 2048/512/2048 train/val/test; batch32,
  6000 updates, clip1.0, gate NMSE<=0.01, CPU single thread.
- Models (4×3=12): `ARC_N14` (width14 lr0.001); three minimal Transformer
  models identical to prior pilot (one encoder layer d_model8 nhead2 ff16
  GELU norm_first, 6-token repeated input, scalar readout at steps 2/4/6)
  with Adam lr **0.0001, 0.0003, 0.001**: `TRANSFORMER_1L_D8_LR0001`,
  `_LR0003`, `_LR0010`.
- Pre-run manifest hashes scripts/config/dataset; checkpoints/records external;
  validation every 500; final test gate.
- **Selection (validation only):** among the three Transformer models choose
  highest final validation pass count, then lower median final validation mean
  NMSE, then fixed config order (LR0001, LR0003, LR0010). No test data used.
- **Verdicts:** `H15_TF_TUNED_ARC_QUALITY_SUPPORTED` iff ARC_N14 test pass count
  >= selected TF pass count AND ARC median final mean test NMSE <= selected TF
  median; `H15_TF_TUNED_ARC_PARAM_EFFICIENCY_SUPPORTED` iff quality supported
  AND ARC params <= selected TF params AND ARC analytic MAC/ex <= selected TF
  MAC/ex; else NOT_SUPPORTED. Report all models/CPU; no threshold changes.

## Limits

One task, 3 fresh seeds, LR grid only on one small Transformer layer, ARC width
14 only; no Looped Transformer/Mamba/RWKV/RNN/language/GPU/FLOP matching or
broad H15/R16/R17/final-target claim. Remaining 576/2000 attempts.

## Artifacts

`src/h15tt_freeze.py`, `src/h15tt_runner.py`, `src/h15tt_archive_manifest.py`,
`src/h15tt_verify.py`, config `configs/h15_transformer_tuned_v1.json`,
`experiments/h15_transformer_tuned_v1/`, `reports/H15_TRANSFORMER_TUNED_V1.md`.
