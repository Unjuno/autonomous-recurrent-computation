# H06/R05/R12 init-gradient analysis v1 (zero-learning reanalysis)

Status: fixed before execution. Date: 2026-12-19. Zero new learning attempts (cumulative ledger unchanged at 3,203). User-authorized no-fixed-cap phase.

## Scope

Whole-matrix W0 statistics (spectrum: trivial for the QR orthogonal init; coarse orientation; coordinate-space input/readout alignment) did not predict outcomes. This v1 measures **data-dependent** init structure: at W0, the TaskA/TaskB gradients and their geometry, including how much gradient energy lies in the readout rows and input columns, and correlates with the recorded combined error over the 20 JOINT_10K records of h06_seed_variance_v2.

## Frozen data and method

- Source: the 20 records of `~/ARC_Library/ARC_AOS_h06_seed_variance_v2/records/*.json` (width14 JOINT_10K, same task family), each with seed and final_combined_test_mean; SHA256 in the local manifest. The source dataset is `~/ARC_Library/ARC_AOS_h06_seed_variance_v2/data/h06sv_dataset.npz`.
- W0 per record = QR orthogonal init from the seed; task gradients gA, gB at W0 with the frozen kernel A2 (c=0, active times (1,3,5)) on the full task train sets.
- Features:
  - `grad_norm_A`, `grad_norm_B`
  - `cos_AB` = cosine(gA, gB)
  - `min_angle_gA_gB` = smallest principal angle (degrees) between top-4 left singular subspaces
  - `readout_frac_A` = ||W0[12:14,:] @ gA||_F / ||gA||_F (likewise `_B`)
  - `input_frac_A` = ||gA @ W0[:,0:2]||_F / ||gA||_F (likewise `_B`)
- Spearman rho of each feature vs final combined error (ties averaged); `best_feature`, `best_abs_rho`.
- `H06_INIT_GRADIENT_PREDICTIVE_EXPLORATORY` iff best_abs_rho >= .7; else `H06_INIT_GRADIENT_NOT_PREDICTIVE_EXPLORATORY` (overall verdict).

## Limits

n=20 records, one task family and width; reconstructed W0 assumes the standard QR init; c=0; descriptive only, no causal intervention; zero-learning reanalysis; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06ig_runner.py`, `src/h06ig_verify.py`, config `configs/h06_init_gradient_v1.json`, `experiments/h06_init_gradient_v1/` (manifest, analysis, verification, README), `reports/H06_INIT_GRADIENT_V1.md`.
