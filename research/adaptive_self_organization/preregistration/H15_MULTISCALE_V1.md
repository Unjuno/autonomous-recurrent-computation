# H15/R16/R17 multi-task multi-width scaling pilot v2 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered bounded pilot. Bounded new learning attempts **36** (6 models ×
2 synthetic tasks × 3 fresh seeds); ledger 1,505 -> **1,541/2,000**
(remaining 459).

## Scope

Extend prior single-task N14/N28 scaling pilots to two synthetic tasks and
three scales for ARC (widths 14/28/56) and LSTM (hidden 8/16/32), testing
whether the narrow multi-scale quality/efficiency comparison holds at a larger
matched scale and reporting descriptive R17 ratios. Not a tuned multi-arch
sweep, language study, scaling-law proof, or final-target claim.

## Frozen design

- Fresh data seed `2026125000`; fresh model seeds `2026125001..5003`; raw
  uniform[-1,1]² train 2048 / validation 512 / test 2048. Two target families:
  - `polynomial`: `[0.5u², 0.5uv, 0.5u³]`.
  - `nonpolynomial`: `[0.5 sin(πu), 0.5|v|, 0.5u/(1+v²)]`.
  Active output times 2/4/6 (indices1/3/5), horizon6, batch32, 6000 updates,
  clip1.0, gate all-output NMSE <=0.01, CPU single thread.
- Models (6 ×2 families ×3 seeds =36 runs):
  - ARC widths 14/28/56 (`ARC_N14`, `ARC_N28`, `ARC_N56`): K1 A2 anchored
    spline, Adam lr0.001, params `w²+8w` (308/1008/3584), analytic dense MAC/ex
    `horizon*w²` (1,176/4,704/18,816).
  - LSTM hidden 8/16/32 (`LSTM_H8`, `LSTM_H16`, `LSTM_H32`): existing
    `LSTMBaseline` (raw repeated6, scalar learned head at steps2/4/6), Adam
    lr0.003, params `4h²+17h+1` (393/1297/4641), analytic MAC/ex
    `4*horizon*(2h+h²)+3h+3` (1,947/6,963/26,211).
- Pre-run manifest hashes prereg/config/scripts/dataset (and unchanged existing
  `h15_lstm_model.py`, `model_kernel_v1.py`, `arc/core.py`); checkpoints/records
  external with archive manifest; independent verifier replays all 36
  checkpoints, hashes, summaries/verdicts/ledger.
- **Narrow verdicts (fixed):** largest matched-scale comparison ARC_N56 vs
  LSTM_H32 per family. `H15_MULTISCALE_ARC_QUALITY_SUPPORTED` iff on both
  families ARC_N56 final test pass count >= LSTM_H32 pass count AND ARC_N56
  median final mean test NMSE <= LSTM_H32 median. Otherwise NOT_SUPPORTED.
  `H15_MULTISCALE_ARC_PARAM_MAC_EFFICIENCY_SUPPORTED` iff quality supported AND
  (identically across tasks) ARC_N56 params <= LSTM_H32 params AND analytic
  MAC/ex <= LSTM_H32 MAC/ex; otherwise NOT_SUPPORTED. Report all scales,
  families, pass counts, CPU and descriptive R17 ratios/slopes; no threshold
  changes after outcomes.

## Limits

Two synthetic tasks, 3 fresh seeds, six fixed-width models, 6000 updates, one
CPU/backend; NumPy-vs-PyTorch CPU timing confounded; 3 points per
architecture/task are descriptive only and not a scaling-law verification. No
tuned Transformer/Mamba/RWKV/S6/GRU, no language/KV-cache test, no
parameter-MAC matching across all scales, no circuit sharing or final-target
claim. Remaining 459/2000 attempts.

## Artifacts

`src/h15ms_freeze.py`, `src/h15ms_runner.py`, `src/h15ms_archive_manifest.py`,
`src/h15ms_verify.py`, config `configs/h15_multiscale_v1.json`,
`experiments/h15_multiscale_v1/`, `reports/H15_MULTISCALE_V1.md`.
