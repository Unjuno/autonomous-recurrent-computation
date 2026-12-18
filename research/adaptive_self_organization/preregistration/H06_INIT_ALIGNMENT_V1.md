# H06/R05/R12 init-alignment analysis v1 (zero-learning reanalysis)

Status: fixed before execution. Date: 2026-12-19. Zero new learning attempts (cumulative ledger unchanged at 3,203). User-authorized no-fixed-cap phase.

## Scope

The initialization effect (eta^2 .861) was not explained by W0 singular-value statistics or by coarse orientation changes (orthogonal similarity, readout permutation; eta^2 variant .145, residual .758). This zero-learning v1 tests a finer hypothesis: the alignment of W0 with the task input and readout directions. It reconstructs each run's deterministic W0 from its seed and correlates alignment features with the recorded final combined test error across the 20 JOINT_10K records of h06_seed_variance_v2.

## Frozen data and method

- Source: the 20 records of `~/ARC_Library/ARC_AOS_h06_seed_variance_v2/records/*.json` (arm JOINT_10K, width14, plain core, same task family), each with seed and final_combined_test_mean; their SHA256 in the local manifest.
- W0 reconstructed per record as the deterministic QR orthogonal init: rng = default_rng(seed); q,r = qr(rng.normal(14,14)); q * sign(diag(r)).
- Features:
  - `readout_row_norm` = ||W0[12:14,:]||_F
  - `input_col_norm` = ||W0[:,0:2]||_F
  - `readout_input_1hop` = ||W0[12:14,:] @ W0[:,0:2]||_F
  - `readout_input_2hop` = ||W0[12:14,:] @ W0 @ W0[:,0:2]||_F
  - `readout_taskchan` = ||W0[12:14,:] @ W0[:,2:5]||_F
  - `min_angle_readout_vs_input` = smallest principal angle (degrees) between the row space of W0[12:14,:] and the column space of W0[:,0:5]
- Spearman rho of each feature vs final combined test error over the 20 records (ties averaged); `best_feature`, `best_abs_rho`.
- `H06_INIT_ALIGNMENT_PREDICTIVE_EXPLORATORY` iff best_abs_rho >= .7; else `H06_INIT_ALIGNMENT_NOT_PREDICTIVE_EXPLORATORY` (overall verdict).

## Limits

n=20 records from one task family and one width; reconstructed W0 assumes the standard QR init; descriptive only, no causal intervention; zero-learning reanalysis; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06ia_runner.py`, `src/h06ia_verify.py`, config `configs/h06_init_alignment_v1.json`, `experiments/h06_init_alignment_v1/` (manifest, analysis, verification, README), `reports/H06_INIT_ALIGNMENT_V1.md`.
