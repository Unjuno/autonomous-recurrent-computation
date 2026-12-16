# H15/R16/R17 tuned LSTM width-scaling multi-task pilot v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered bounded pilot. Bounded new learning attempts **72** (12 models ×
2 synthetic tasks × 3 fresh seeds); ledger 1,781 -> **1,853/2,000** (remaining
147).

## Scope

Combine prior tuned-LR and width-scaling pilots: tune LSTM hidden sizes
8/16/32 over 3 LR candidates on validation and compare with ARC widths14/28/56
on two synthetic tasks. Still a small two-task pilot; not a full modern
multi-architecture/scaling-law or language/final-target verification.

## Frozen design

- Fresh data seed `2026126200`; fresh model seeds `2026126201..6203`; raw
  uniform[-1,1]^2 train2048/val512/test2048; tasks polynomial
  `[0.5u²,0.5uv,0.5u³]` and nonpolynomial
  `[0.5sin(πu),0.5|v|,0.5u/(1+v²)]`; horizon6, active outputs2/4/6, batch32,
  6000 updates, clip1.0, gate all-output NMSE<=0.01, CPU single thread.
- Models (12×2×3=72 runs):
  - ARC_N14/N28/N56: K1 A2 widths14/28/56, lr0.001, params308/1008/3584,
    analytic dense MAC/ex1,176/4,704/18,816.
  - LSTM hidden8/16/32 (`LSTMBaseline`, existing `h15_lstm_model.py`) × LR
    {0.0003,0.001,0.003}: 9 configurations (`LSTM_H{8,16,32}_LR{0003,0010,0030}`),
    params `4h²+17h+1` (393/1297/4641), analytic MAC/ex
    `4*horizon*(2h+h²)+3h+3` (1,947/6,963/26,211).
- Pre-run manifest hashes prereg/config/scripts/model/kernel/core/dataset;
  checkpoints/records external with archive manifest; independent verifier
  replays all72 checkpoints, params/MAC, quality, selection/verdicts/ledger.
- **Validation-only LR selection per task and LSTM width:** among its 3 LR
  candidates choose highest final validation pass count (n/3), lower median
  final validation mean NMSE, then fixed order LR0003,LR0010,LR0030. Test data
  never used for selection.
- **Verdicts (fixed):** largest-scale matched comparison ARC_N56 vs
  validation-selected LSTM_H32 per task: quality true iff ARC_N56 test pass
  count >= LSTM_H32 pass count AND ARC_N56 median final mean test NMSE <=
  LSTM_H32 median; param/MAC efficiency true iff quality AND ARC_N56 params <=
  selected LSTM_H32 params AND ARC_N56 analytic MAC <= selected LSTM_H32 MAC.
  `H15_TUNED_LSTMSCALE_ARC_QUALITY_SUPPORTED` iff quality true on both tasks;
  `H15_TUNED_LSTMSCALE_ARC_PARAM_MAC_EFFICIENCY_SUPPORTED` iff param/MAC true
  on both tasks; else NOT_SUPPORTED. Report all models/scales/LR candidates,
  selections and descriptive scaling ratios/slopes; no threshold changes after
  outcomes.

## Limits

Two synthetic tasks, 3 fresh seeds, 6000 updates, LSTM widths8/16/32 with
3-point LR grid selected on validation, ARC widths14/28/56 fixed lr, CPU/
NumPy-vs-PyTorch timing confounded. No Transformer/Mamba/RWKV/S6/multi-width
Transformer scaling/language/KV-cache/theorem or broad H15/R16/R17/
final-target claim. Remaining147/2000 attempts.

## Artifacts

`src/h15lsc_freeze.py`, `src/h15lsc_runner.py`,
`src/h15lsc_archive_manifest.py`, `src/h15lsc_verify.py`,
config `configs/h15_tuned_lstm_scaling_v1.json`,
`experiments/h15_tuned_lstm_scaling_v1/`,
`reports/H15_TUNED_LSTM_SCALING_V1.md`.
