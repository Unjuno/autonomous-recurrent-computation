# H15/R16 ARC vs LSTM baseline pilot v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered pilot. Bounded new learning attempts **9** (3 models × 3 fresh
seeds); ledger 1,424 -> **1,433/2,000** (remaining 567).

## Scope

Add a standard LSTM recurrent baseline to the small ARC comparison set on one
fresh synthetic polynomial task. Not a sweep or language study.

## Frozen design

- Fresh data seed `2026124300`; model seeds `2026124301..4303`; task
  `[0.5u²,0.5uv,0.5u³]`; horizon6; 2048/512/2048 train/val/test; batch32,
  6000 updates, clip1.0, gate NMSE<=0.01, CPU single thread.
- Models (3×3=9): `ARC_N14` (K1 A2 width14 lr0.001), `ARC_N28` (width28
  lr0.001), `LSTM_H8` (PyTorch `nn.LSTM(2,8,batch_first=True)`, raw (u,v)
  repeated at 6 steps, scalar linear readout 8→1 at steps 2/4/6, Adam
  lr0.003, params and analytic MAC recorded). Minimal untuned LSTM baseline.
- Pre-run manifest hashes scripts/config/dataset; validation every 500; final
  test gate; external archive manifest hashes.
- **Verdict:** matched comparison ARC_N14 vs LSTM_H8:
  `H15_LSTM_ARC_QUALITY_SUPPORTED` iff ARC_N14 test pass count >= LSTM pass
  count AND ARC_N14 median final mean test NMSE <= LSTM median;
  `H15_LSTM_ARC_PARAM_EFFICIENCY_SUPPORTED` iff quality supported AND ARC params
  <= LSTM params AND ARC analytic MAC/ex <= LSTM analytic MAC/ex; else
  NOT_SUPPORTED. Report ARC_N28 and cross-width ratio descriptively (R17); no
  threshold changes.

## Limits

One task, 3 fresh seeds, 2 ARC widths vs one small untuned LSTM; LSTM differs
in learned scalar readout/input repetition; CPU timing NumPy-vs-PyTorch
confounded; no Transformer/Mamba/RWKV/language/GPU/FLOP matching or broad
H15/R16/R17/final-target claim. Remaining 567/2000 attempts.

## Artifacts

`src/h15l_freeze.py`, `src/h15_lstm_model.py`, `src/h15l_runner.py`,
`src/h15l_archive_manifest.py`, `src/h15l_verify.py`,
config `configs/h15_lstm_v1.json`, `experiments/h15_lstm_v1/`,
`reports/H15_LSTM_V1.md`.
