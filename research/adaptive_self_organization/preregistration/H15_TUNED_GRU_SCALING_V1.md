# H15/R16/R17 tuned GRU width-scaling multi-task pilot v1 — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered bounded pilot under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**72** (12 model configurations ×2 tasks ×3 fresh seeds); prior cumulative
ledger2,078 -> **2,150** (no fixed cap).

## Scope

Prior H15 studies tuned LSTM/GRU only at hidden16 or one fixed size, and ran
LSTM width scaling8/16/32; GRU width scaling with validation LR selection has
not been tested. This v1 compares ARC widths14/28/56 with GRU hidden8/16/32
over3 LR candidates selected on validation across polynomial/nonpolynomial
tasks. Still a two-task synthetic pilot; no full modern multi-architecture/
scaling-law, language, GPU/FLOP-matched or final-target claim.

## Frozen design

- Fresh data seed `2026127500`; fresh model seeds `2026127501..7503`; raw
  uniform[-1,1]^2 train2048/val512/test2048. Tasks polynomial
  `[0.5u²,0.5uv,0.5u³]` and nonpolynomial
  `[0.5sin(πu),0.5|v|,0.5u/(1+v²)]`; horizon6, active outputs[1,3,5], batch32,
  6000 updates, clip1.0, gate all-output NMSE<=0.01, CPU single thread.
  Dataset raw SHA256 in pre-run manifest.
- Models (12 configurations ×2 tasks ×3 seeds=72 runs):
  - `ARC_N14/N28/N56`: K1 A2 widths14/28/56, lr0.001, params308/1008/3584,
    analytic dense MAC/example1,176/4,704/18,816.
  - `GRU_H8/H16/H32` (`GRUBaseline`, existing `h15_gru_model.py`) × LR
    {0.0003,0.001,0.003}: 9 configurations
    `GRU_H{8,16,32}_LR{0003,0010,0030}`, params exact
    `3h²+13h+1` (297/977/3489), analytic MAC/example
    `horizon*(3*(2h+h²))+3h+3` (1,467/5,235/19,683).
- Pre-run manifest hashes prereg/config/scripts/models/kernel/core/dataset;
  checkpoints/records external with archive manifest; independent verifier
  replays all72 checkpoints, params/MAC, quality, selection/verdicts/ledger.
- **Validation-only LR selection per task and GRU width:** among its3 LR
  candidates choose highest final validation pass count(n/3), then lower median
  final validation mean NMSE, then fixed LR order0003,0010,0030. Test never
  used for selection.
- **Verdicts (fixed):** largest-scale matched comparison ARC_N56 vs
  validation-selected GRU_H32 per task: quality true iff ARC_N56 test pass
  count>=GRU_H32 pass count AND ARC_N56 median final mean test NMSE<=
  GRU_H32 median; param/MAC efficiency true iff quality AND ARC_N56 params<=
  selected GRU_H32 params AND ARC_N56 analytic MAC<=selected GRU_H32 MAC.
  `H15_TUNED_GRUSCALE_ARC_QUALITY_SUPPORTED` iff quality true on both tasks;
  `H15_TUNED_GRUSCALE_ARC_PARAM_MAC_EFFICIENCY_SUPPORTED` iff param/MAC true
  on both tasks; else NOT_SUPPORTED. Report all models/scales/LR candidates,
  selections and descriptive3-point ratios/slopes; no threshold changes after
  outcomes.

## Limits

Two synthetic tasks,3 fresh seeds,6000 updates, GRU widths8/16/32 with3-point
validation LR grid, ARC widths14/28/56 fixed lr, CPU/PyTorch-vs-NumPy timing
confounded; no Transformer/Mamba/RWKV/modern LLM/multi-width Transformer
scaling/language/KV-cache/theorem or broad H15/R16/R17/final-target claim.

## Artifacts

`src/h15gsc_freeze.py`, `src/h15gsc_runner.py`,
`src/h15gsc_archive_manifest.py`, `src/h15gsc_verify.py`,
config `configs/h15_tuned_gru_scaling_v1.json`,
`experiments/h15_tuned_gru_scaling_v1/`,
`reports/H15_TUNED_GRU_SCALING_V1.md`.
