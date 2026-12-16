# H15/R16/R17 tuned Transformer width-scaling multi-task pilot v2 — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered bounded pilot. Bounded new learning attempts **54** (9 model
configurations ×2 tasks ×3 fresh seeds); ledger 1,919 -> **1,973/2,000**
(remaining 27).

## Scope and change from prior H15 Transformer pilots

Prior `h15_tuned_transformer_v1` tested a single Transformer width d16 over 4
LR candidates and one task-relation pair; it did not test width scaling.
Prior `h15_tuned_lstm_scaling_v1` scaled LSTM/ARC but not Transformers. This
study tests 3-point tuned 2-layer Transformer width scaling d8/d16/d24 (2 LR
candidates validation-selected per task and width) against ARC widths
14/28/56 on two fresh synthetic tasks. Still a small two-task pilot, not full
modern multi-architecture/scaling laws, language, GPUs or final targets.

## Frozen design

- Fresh data seed `2026126700`; fresh model seeds `2026126701..6703`; raw
  i.i.d. uniform[-1,1]^2 train2048/validation512/test2048. Tasks: polynomial
  `[0.5u²,0.5uv,0.5u³]`; nonpolynomial
  `[0.5sin(πu),0.5|v|,0.5u/(1+v²)]`; horizon6, active output times [1,3,5],
  batch32, 6000 updates, clip1.0, gate all-output NMSE≤0.01, CPU single thread.
  Dataset raw SHA256 in pre-run manifest.
- Models (9 configurations ×2 tasks ×3 seeds =54 runs):
  - `ARC_N14/ARC_N28/ARC_N56`: K1 A2 fixed-state widths14/28/56, lr0.001,
    params308/1008/3584, analytic dense MAC/example 1,176/4,704/18,816.
  - `TF2L_D8_LR0010`, `TF2L_D8_LR0030`; `TF2L_D16_LR0010`,
    `TF2L_D16_LR0030`; `TF2L_D24_LR0010`, `TF2L_D24_LR0030`:
    `Transformer2LBaseline` learned positional embeddings, 2 encoder layers,
    nhead2, ff=2×d_model (16/32/48), dropout0, lr {0.001,0.003}, params and
    analytic MAC recorded (`nlayers*horizon*(4d²+2d*ff)+horizon*2d+3d`).
- Pre-run manifest hashes prereg/config/scripts/model/kernel/core/dataset;
  checkpoints/records external with archive manifest; independent verifier
  replays all54 checkpoints, params/MAC, quality, validation-only LR
  selection, criteria, descriptive scaling, verdicts and ledger.
- **Validation-only LR selection per task and Transformer width:** among its
  2 LR candidates choose highest final validation pass count (n/3), then lower
  median final validation mean NMSE, then fixed order LR0010,LR0030. Test
  never used for selection.
- **Verdicts (fixed):** largest-scale matched comparison ARC_N56 vs
  validation-selected TF2L_D24 per task: quality true iff ARC_N56 test pass
  count ≥ selected TF_D24 pass count AND ARC_N56 median final mean test NMSE ≤
  selected TF_D24 median; param/MAC efficiency true iff quality AND ARC_N56
  params ≤ selected TF_D24 params AND ARC_N56 analytic MAC ≤ selected TF_D24
  MAC. `H15_TUNED_TFSCALE_ARC_QUALITY_SUPPORTED` iff quality true on both
  tasks; `H15_TUNED_TFSCALE_ARC_PARAM_MAC_EFFICIENCY_SUPPORTED` iff param/MAC
  true on both tasks; else NOT_SUPPORTED. Descriptive 3-point scaling ratios
  and log-log slopes for ARC and validation-selected TF widths reported; no
  scaling-law claim from 3 points.

## Limits

Two synthetic tasks, 3 fresh seeds, 6000 updates, Transformer widths8/16/24
(ff16/32/48) with 2-point LR grid selected on validation, ARC widths14/28/56
fixed lr, CPU/PyTorch-vs-NumPy timing confounded; no d32+/Mamba/RWKV/modern
LLM/language/KV-cache/GPU/FLOP-matched/theorem or broad H15/R16/R17/
final-target claim. Remaining27/2000 attempts.

## Artifacts

`src/h15tfs_freeze.py`, `src/h15tfs_runner.py`,
`src/h15tfs_archive_manifest.py`, `src/h15tfs_verify.py`,
config `configs/h15_tuned_transformer_scaling_v2.json`,
`experiments/h15_tuned_transformer_scaling_v2/`,
`reports/H15_TUNED_TRANSFORMER_SCALING_V2.md`.
