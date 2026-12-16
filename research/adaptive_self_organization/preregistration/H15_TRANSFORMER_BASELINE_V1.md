# H15/R16 ARC vs standard Transformer baseline pilot v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered pilot. Bounded new learning attempts **6** (2 models × 3 fresh
seeds); ledger 1,406 -> **1,412/2,000** (remaining 588).

## Scope

Minimal standard Transformer baseline comparison to ARC on one fresh
synthetic polynomial task. Not an architecture sweep or language study.

## Frozen design

- Fresh data seed `2026124100`; model seeds `2026124101..4103`; task
  `[0.5u²,0.5uv,0.5u³]` active times 2/4/6; 2048/512/2048 train/val/test;
  batch32, 6000 updates, clip1.0, gate NMSE<=0.01, CPU single thread.
- Models (2×3=6): `ARC_N14` (K1 A2 width14 lr0.001, 308 params), and
  `TRANSFORMER_1L_D8` (raw input (u,v) repeated as 6-token sequence, linear
  embedding 2→8, one `nn.TransformerEncoderLayer` d_model=8 nhead=2
  dim_feedforward=16 GELU dropout0 norm_first=True, linear scalar readout
  8→1 at steps 2/4/6, Adam lr0.001, params recorded exactly, analytic dense
  MAC/ex recorded).
- Pre-run manifest hashes scripts/config/dataset; checkpoints/records external
  with archive manifest; validation every 500; final test gate.
- **Verdict:** `H15_TRANSFORMER_ARC_QUALITY_SUPPORTED` iff ARC_N14 final test
  pass count >= Transformer pass count AND ARC_N14 median final mean test NMSE
  <= Transformer median; `H15_TRANSFORMER_ARC_PARAM_MAC_EFFICIENCY_SUPPORTED`
  iff quality supported AND ARC params <= Transformer params AND ARC analytic
  MAC/ex <= Transformer analytic MAC/ex; else NOT_SUPPORTED. Report CPU/wall
  descriptively (NumPy-vs-PyTorch confounded); no threshold changes.

## Limits

One task, 3 fresh seeds, one small untuned Transformer layer, ARC width14 only;
no Looped Transformer/Mamba/RWKV/RNN comparison in this study, no language,
GPU/FLOP matching or broad H15/R16/R17/final-target claim. Remaining 588/2000
attempts.

## Artifacts

`src/h15t_freeze.py`, `src/h15_transformer_model.py`, `src/h15t_runner.py`,
`src/h15t_archive_manifest.py`, `src/h15t_verify.py`,
config `configs/h15_transformer_v1.json`, `experiments/h15_transformer_v1/`,
`reports/H15_TRANSFORMER_V1.md`.
