# H15/R16/R17 ARC vs GRU baseline pilot v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered pilot. Bounded new learning attempts **9** (3 models × 3 fresh
seeds); ledger 1,397 -> **1,406/2,000** (remaining 594).

## Scope

Add a standard GRU recurrent baseline to the small ARC comparison set, on one
fresh synthetic polynomial task at widths 14/28 (ARC) vs GRU hidden 8. Minimal
pilot; not language, not Mamba/RWKV, no broad superiority or scaling-law claim.

## Frozen design

- Fresh data seed `2026124000`; model seeds `2026124001..4003`; task
  `[0.5u²,0.5uv,0.5u³]` active times 2/4/6; 2048/512/2048 train/val/test;
  batch32, 6000 updates, clip1.0, gate NMSE<=0.01, CPU single thread.
- Models (3×3=9): `ARC_N14` (K1 A2 width14 lr0.001), `ARC_N28` (K1 A2 width28
  lr0.001), `GRU_H8` (PyTorch `nn.GRU(2,8,batch_first=True)`, raw `(u,v)` input
  repeated at 6 steps, scalar linear readout 8→1 at steps 2/4/6, 273 params,
  Adam lr0.003, analytic dense MAC/ex recorded).
- Pre-run manifest hashes scripts/config/dataset; checkpoints/records external
  with archive manifest hashes; validation every 500; final test all-output
  gate.
- **Verdict:** matched comparison ARC_N14 vs GRU_H8:
  `H15_RNN_ARC_QUALITY_SUPPORTED` iff ARC_N14 test pass count >= GRU test pass
  count AND ARC_N14 median final mean test NMSE <= GRU median; else
  NOT_SUPPORTED. `H15_RNN_ARC_PARAM_EFFICIENCY_SUPPORTED` iff quality supported
  AND ARC_N14 params <= GRU params (308 vs 273 expected) AND analytic MAC/ex <=
  GRU MAC/ex; else NOT_SUPPORTED. Report ARC_N28 and cross-width ratios
  descriptively (R17), no threshold changes after outcomes.

## Limits

One task, 3 fresh seeds, 2 ARC widths vs one small GRU; GRU differs in learned
readout/input repetition and is minimally tuned; CPU timing NumPy-vs-PyTorch
confounded; no Mamba/RWKV/Transformer/language/GPU/FLOP matching or broad
H15/R16/R17 or final-target claim. Remaining 594/2000 attempts.

## Artifacts

`src/h15g_freeze.py`, `src/h15_gru_model.py`, `src/h15g_runner.py`,
`src/h15g_archive_manifest.py`, `src/h15g_verify.py`,
config `configs/h15_gru_v1.json`, `experiments/h15_gru_v1/`,
`reports/H15_GRU_V1.md`.
