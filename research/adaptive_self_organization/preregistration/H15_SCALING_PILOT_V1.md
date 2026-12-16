# H15/R16/R17 scaling pilot v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered version. Bounded new learning attempts: **9** (3 models × 3 fresh
seeds); ledger 1,343 -> **1,352/2,000** (remaining 648).

## Scope

Minimal state-width/baseline scaling pilot for H15/R16/R17: fresh synthetic
polynomial task, fresh seeds, compare ARC at behavior widths 14/28 and a
minimal Looped Transformer matched to state width 28 (N=28 tokens, d_model=8,
mlp=16, one shared attention+MLP block looped 6 times). Not a tuned
Transformer/Mamba/RWKV/RNN comparison; no language or broad superiority claim.

## Frozen design

- Fresh data seed `2026123100`; fresh model seeds `2026123101..3103`; task
  outputs `[0.5u²,0.5uv,0.5u³]` at active times 2/4/6; raw uniform[-1,1]²,
  train/val/test 2048/512/2048; batch 32, 6,000 updates, Adam lr 0.001, clip
  1.0, gate all-output NMSE <=0.01, single CPU thread.
- Models:
  - `ARC_N14`: width 14, K1 A2 (308 params, analytic dense MAC/ex 1,176).
  - `ARC_N28`: width 28, K1 A2 (1,008 params, analytic dense MAC/ex 4,704).
  - `LOOPED_TF_N28_D8`: N=28 tokens, d_model=8, mlp=16, same block as prior
    pilot module `src/h15_looped_transformer_model.py` (imported unchanged;
    params recorded exactly), 6 loops, readout mean-token linear at loop times
    2/4/6.
- Save checkpoints/records externally with SHA256 manifest; pre-run manifest
  hashes config/prereg/scripts/dataset before launch; independent verifier
  replays checkpoint hashes/quality and decision.

## Frozen decision rules

- Per-run success: status `ok`, final val and test NMSE <=0.01.
- Matched-width H15 pilot verdict `H15_SCALING_ARC_PARAM_EFFICIENT_SUPPORTED`
  iff ARC_N28 final test pass count >= TF pass count AND ARC_N28 median final
  mean test NMSE <= TF median AND ARC_N28 stored trainable parameter count <=
  TF parameter count; otherwise `H15_SCALING_ARC_PARAM_EFFICIENT_NOT_SUPPORTED`.
- R17 scaling is descriptive: report parameter, analytic dense MAC/ex, median
  final mean test NMSE, pass count and CPU for ARC_N14 vs ARC_N28 vs TF; no
  scaling-law claim from 3 points/seeds. No threshold changes after outcomes.

## Limits

One synthetic task, three fresh seeds, 6,000 updates, one CPU thread, one
minimal untuned TF size; no tuned LR sweep, no Mamba/RWKV/RNN, no language, no
GPU or FLOP-matched scaling law. Broad H15/R16/R17 and final targets remain
NOT_VERIFIED. Any follow-up must be a new preregistered version within
remaining 648/2,000 attempts.

## Artifacts

- `src/h15_scaling_freeze.py`, `src/h15_scaling_runner.py`,
  `src/h15_scaling_archive_manifest.py`, `src/h15_scaling_verify.py`,
  config `configs/h15_scaling_pilot_v1.json`,
  `experiments/h15_scaling_pilot_v1/`, `reports/H15_SCALING_PILOT_V1.md`.
