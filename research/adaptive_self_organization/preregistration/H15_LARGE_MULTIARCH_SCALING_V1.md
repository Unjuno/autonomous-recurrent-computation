# H15/R16/R17 large-width multi-architecture tuned scaling pilot v1 — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**78** (13 configurations ×2 fresh task families ×3 fresh seeds); prior
cumulative ledger2,336 -> **2,414** (no fixed cap).

## Scope

Prior H15 tuned scaling studies covered ARC widths14/28/56 vs GRU hidden
8/16/32, LSTM hidden8/16/32 and Transformer d8/d16/d24; largest ARC_N56 lost
quality to selected GRU_H32 on both old tasks and lost nonpolynomial quality
to Transformer/LSTM, with mixed parameter/MAC results. This v1 extends to
**larger model scales** and **new task families/seeds**: ARC widths28/56/112,
GRU hidden16/32/64 (validation-selected 2-LR grid), 2-layer Transformer
d16/d32 (validation-selected 2-LR grid) on new trig and radial-rational
synthetic tasks. Fresh seeds/data; CPU single-thread runs (8 parallel
workers; per-run CPU timing). Narrow synthetic proxy only; no broad
scaling-law, modern-LLM, language/KV-cache, GPU/FLOP-matched hardware or
broad H15/R16/R17/final-target claim.

## Frozen tasks and models

- Fresh data seed `2026128800`; fresh model seeds `2026128801..8803`.
  Raw uniform[-1,1]^2 split train2048, validation512, test2048.
  Two new 3-output families at active times `[1,3,5]` horizon6:
  - `trig`: `[0.5*sin(pi*u/2)*cos(pi*v/2), 0.5*cos(pi*u/2)*sin(pi*v/2),
    0.5*sin(pi*u/2)*sin(pi*v/2)]`.
  - `radial`: `[0.5*u/(1+u²), 0.5*v/(1+v²), 0.5*(u²−v²)/(1+u²+v²)]`.
  Dataset raw SHA256 in pre-run manifest.
- Entries (13 configurations ×2 families ×3 seeds=78 runs):
  - `ARC_N28`, `ARC_N56`, `ARC_N112`: K1 A2 width28/56/112, lr0.001 fixed
    (prior ARC convention), params 1008/3584/13440, analytic MAC/ex
    4704/18816/75264.
  - `GRU_H16_LR0010/LR0030`, `GRU_H32_LR0010/LR0030`,
    `GRU_H64_LR0010/LR0030`: `GRUBaseline(hidden16/32/64,horizon6)`,
    lr∈{0.001,0.003}; validation LR selection per family×width by highest
    final_val_pass_count, then lower median final_val_mean, then fixed order
    LR0010 before LR0030.
  - `TF_D16_LR0010/LR0030`, `TF_D32_LR0010/LR0030`:
    `Transformer2LBaseline(d_model16/32,nhead2,ff32/64,nlayers2,horizon6)`,
    same validation LR selection per family×width.
- Training: batch32, Adam, clip1.0,6000 updates, evaluation every500,
  gate all three outputs NMSE≤0.01 on validation/test, CPU single thread per
  run (8 parallel workers; per-run CPU timing recorded). Dataset raw SHA256 in
  pre-run manifest.

## Frozen criteria and verdicts

- Summary per family×model over3 seeds: val/test pass counts, median
  val/test mean NMSE, params, analytic MAC/example, median CPU; full history
  and checkpoint hashes.
- Validation selection for each family×GRU hidden16/32/64 and TF d16/d32 as
  above. Largest-scale comparisons for each family:
  ARC_N112 vs selected GRU_H64 and ARC_N112 vs selected TF_D32:
  `quality` true iff ARC final_test_pass_count ≥ baseline pass count AND
  ARC median final_test_mean ≤ baseline median; separate flags params_le,
  mac_le; `param_mac_efficiency` true iff quality AND params≤ AND MAC≤.
- Overall verdicts:
  `H15_LARGE_ARC_VS_GRU_QUALITY_SUPPORTED` iff quality true for both
  families vs selected GRU_H64; analog `_VS_GRU_PARAM_MAC_EFFICIENCY_`,
  `_VS_TF_QUALITY_`, `_VS_TF_PARAM_MAC_EFFICIENCY_`;
  overall `H15_LARGE_MULTIARCH_ARC_QUALITY_SUPPORTED` iff both GRU and TF
  quality true for both families; overall
  `H15_LARGE_MULTIARCH_ARC_PARAM_MAC_EFFICIENCY_SUPPORTED` iff both GRU and
  TF param_mac_efficiency true for both families; else `_NOT_SUPPORTED`.
  Descriptive log-NMSE vs log-params/MAC slopes over three ARC/GRU sizes and
  two TF sizes (TF ratio reported; slopes only descriptive, not scaling law).

## Limits

Two new synthetic smooth tasks,3 fresh seeds,6000 updates,batch32, ARC fixed
lr0.001 vs baseline 2-point lr grid, widths ARC28/56/112, GRU16/32/64,
Transformer d16/d32 with nhead2/ff32/64, CPU single-thread parallel runs;
NumPy-vs-PyTorch timing confounded; only3-point (2-point TF) descriptive
scaling; no Mamba/RWKV/modern LLM, language/KV-cache, GPU/FLOP-matched
hardware, repeated multi-seed intervals or theorem; verifier replays full
training trajectories; broad H15/R16/R17/final-target claim remains
NOT_VERIFIED.

## Artifacts

`src/h15lm_freeze.py`, `src/h15lm_runner.py`,
`src/h15lm_archive_manifest.py`, `src/h15lm_verify.py`,
config `configs/h15_large_multiarch_scaling_v1.json`,
`experiments/h15_large_multiarch_scaling_v1/`,
`reports/H15_LARGE_MULTIARCH_SCALING_V1.md`.
