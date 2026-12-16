# H15/R16/R17 tuned multi-architecture multi-task pilot v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered bounded pilot. Bounded new learning attempts **48** (8
models × 2 synthetic tasks × 3 fresh seeds); ledger 1,577 -> **1,625/2,000**
(remaining 375).

## Scope

Address the untuned-baseline limitation of earlier H15 pilots with a
validation-selected learning-rate grid for LSTM and GRU (hidden16) versus ARC
widths14/28 on two synthetic tasks. This is still a small pilot (one hidden
size per recurrent baseline, 3 LR values, two tasks), not a broad tuned
architecture/scaling-law or language/final-target verification.

## Frozen design

- Fresh data seed `2026125400`; fresh model seeds `2026125401..5403`; raw
  uniform[-1,1]² train2048/val512/test2048; two tasks: `polynomial`
  `[0.5u²,0.5uv,0.5u³]` and `nonpolynomial`
  `[0.5sin(πu),0.5|v|,0.5u/(1+v²)]`; horizon6, active outputs 2/4/6, batch32,
  6000 updates, clip1.0, gate all-output NMSE<=0.01, CPU single thread.
- Models (8 ×2 tasks ×3 seeds =48 runs):
  - ARC `ARC_N14` (K1 A2 width14, lr0.001, params308, MAC/ex1,176) and
    `ARC_N28` (width28, lr0.001, params1,008, MAC/ex4,704).
  - LSTM hidden16 (`LSTMBaseline`, existing `h15_lstm_model.py`) with Adam lr
    in {0.0003,0.001,0.003}: `LSTM_H16_LR0003`, `_LR0010`, `_LR0030`
    (params1,297, analytic MAC/ex6,963).
  - GRU hidden16 (`GRUBaseline`, existing `h15_gru_model.py`) with Adam lr
    in {0.0003,0.001,0.003}: `GRU_H16_LR0003`, `_LR0010`, `_LR0030`
    (params977, analytic MAC/ex5,235).
- Pre-run manifest hashes prereg/config/scripts/unchanged model/kernel files
  and fresh dataset; checkpoints/records external with archive manifest;
  independent verifier replays all 48 checkpoints, params/MAC, metrics,
  selection, verdicts/ledger.
- **Validation-only LR selection per task and baseline family:** among the
  three LR candidates for LSTM (or GRU), choose highest final validation pass
  count (n/3), then lower median final validation mean NMSE, then fixed config
  order (LR0003, LR0010, LR0030). No test data used for selection.
- **Verdicts (fixed):** for each baseline family B in {LSTM, GRU} and each task,
  compare ARC_N28 vs validation-selected B on test: quality true iff
  ARC_N28 final test pass count >= B pass count AND ARC_N28 median final mean
  test NMSE <= B median; param/MAC efficiency true iff quality AND ARC params
  <= B params AND ARC analytic MAC/ex <= B MAC/ex.
  `H15_TUNED_<B>_ARC_QUALITY_SUPPORTED` iff quality true on both tasks; same
  pattern for `_PARAM_MAC_EFFICIENCY_SUPPORTED`; otherwise NOT_SUPPORTED.
  Overall `H15_TUNED_MULTIARCH_ARC_QUALITY_SUPPORTED` iff both families quality
  supported on both tasks; `H15_TUNED_MULTIARCH_ARC_PARAM_MAC_EFFICIENCY_SUPPORTED`
  iff both families param/MAC supported on both tasks; else NOT_SUPPORTED.
  Report all LR candidates, selection, per-task/seed metrics and CPU; no
  thresholds changed after outcomes.

## Limits

Two synthetic tasks, three fresh seeds, 6000 updates, one hidden size16 per
recurrent baseline, 3-point LR grid, ARC widths14/28 only, CPU/NumPy-vs-PyTorch
confounded. No Transformer/Mamba/RWKV/S6/multi-width recurrent LR sweep, no
language/KV-cache, no scaling-law/theorem or broad H15/R16/R17/final-target
claim. Positive/negative applies only to this bounded tuned comparison.
Remaining 375/2000 attempts.

## Artifacts

`src/h15tm_freeze.py`, `src/h15tm_runner.py`, `src/h15tm_archive_manifest.py`,
`src/h15tm_verify.py`, config `configs/h15_tuned_multiarch_v1.json`,
`experiments/h15_tuned_multiarch_v1/`,
`reports/H15_TUNED_MULTIARCH_V1.md`.
