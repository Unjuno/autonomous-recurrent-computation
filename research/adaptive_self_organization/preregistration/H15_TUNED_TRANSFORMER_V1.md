# H15/R16/R17 tuned 2-layer Transformer multi-task pilot v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered bounded pilot. Bounded new learning attempts **36** (6 models ×
2 synthetic tasks × 3 fresh seeds); ledger 1,625 -> **1,661/2,000**
(remaining 339).

## Scope

Address prior H15 Transformer limitations: earlier 1-layer d8 Transformer
baselines repeated identical (u,v) tokens with no positional information, so
all sequence positions were permutation-identical while the task required
three distinct outputs; they were also not LR-tuned across multiple tasks.
This study adds learned positional embeddings and uses a 2-layer d16/nhead2/
ff32 pre-LN GELU Transformer encoder with validation-selected LR grid on two
synthetic tasks, compared against ARC widths14/28. Still a tiny bounded pilot,
not a full modern LLM/Mamba/RWKV/scaling-law or final-target verification.

## Frozen design

- Fresh data seed `2026125500`; fresh model seeds `2026125501..5503`; raw
  uniform[-1,1]^2 train2048/val512/test2048; tasks polynomial
  `[0.5u²,0.5uv,0.5u³]` and nonpolynomial
  `[0.5sin(πu),0.5|v|,0.5u/(1+v²)]`; horizon6, active outputs2/4/6, batch32,
  6000 updates, clip1.0, gate all-output NMSE<=0.01, CPU single thread.
- Models (6×2×3=36 runs):
  - `ARC_N14`, `ARC_N28`: K1 A2 widths14/28, Adam lr0.001, params308/1008,
    analytic dense MAC/ex1,176/4,704.
  - `TF2L_D16_LR0001`, `_LR0003`, `_LR0010`, `_LR0030`: Transformer2LBaseline
    (2 layers d_model16 nhead2 ff32 dropout0 GELU norm_first), learned linear
    embedding 2→16 + learned positional embedding length6, scalar linear head
    16→1 at steps2/4/6 (indices1/3/5), Adam lr {0.0001,0.0003,0.001,0.003},
    params recorded exactly (~4,609), analytic MAC/ex
    `nlayers*horizon*(4*d^2+2*d*ff)+horizon*2*d+3*d` (~24,816).
- Pre-run manifest hashes prereg/config/scripts/model files and fresh dataset;
  checkpoints/records external with archive manifest; independent verifier
  replays all 36 checkpoints, params/MAC, quality and selection/verdicts/ledger.
- **Validation-only model selection per task:** among the four Transformer LR
  candidates choose highest final validation pass count (n/3), then lower
  median final validation mean NMSE, then fixed config order LR0001,0003,0010,
  0030. Test data never used for selection.
- **Verdicts (fixed):** per task compare ARC_N28 vs validation-selected
  Transformer on test: quality true iff ARC_N28 test pass count >= selected TF
  pass count AND ARC_N28 median final mean test NMSE <= TF median; param/MAC
  efficiency true iff quality AND ARC params <= TF params AND ARC analytic
  MAC/ex <= TF MAC/ex. `H15_TUNED_TF2L_ARC_QUALITY_SUPPORTED` iff quality true
  on both tasks; `H15_TUNED_TF2L_ARC_PARAM_MAC_EFFICIENCY_SUPPORTED` iff
  param/MAC true on both tasks; else NOT_SUPPORTED. Report all LR candidates,
  selections, ARC_N14 context, per-task/seed metrics and CPU; no threshold
  changes after outcomes.

## Limits

Two synthetic tasks, 3 fresh seeds, 6000 updates, one 2-layer d16 Transformer
architecture, 4-point LR grid selected on validation, ARC widths14/28 fixed
lr, CPU/NumPy-vs-PyTorch timing confounded. No full modern Transformer/LLM,
Mamba/RWKV/S6, multi-width Transformer scaling, language/KV-cache, theorem or
broad H15/R16/R17/final-target claim. Prior 1-layer no-positional Transformer
results are not modified; this is a new baseline version. Remaining 339/2000
attempts.

## Artifacts

`src/h15_tf2_model.py`, `src/h15ttf_freeze.py`, `src/h15ttf_runner.py`,
`src/h15ttf_archive_manifest.py`, `src/h15ttf_verify.py`,
config `configs/h15_tuned_transformer_v1.json`,
`experiments/h15_tuned_transformer_v1/`,
`reports/H15_TUNED_TRANSFORMER_V1.md`.
