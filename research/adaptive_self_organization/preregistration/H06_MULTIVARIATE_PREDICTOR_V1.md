# H06/R05/R12 multivariate predictor over recorded diagnostics v1 (zero-learning reanalysis) — preregistration

Status: fixed before execution. Date 2026-12-18 Asia/Tokyo. Zero-learning
reanalysis under user-authorized no-fixed-cap phase (no training attempts;
cumulative ledger unchanged at 2,780).

## Scope

v17 found no single feature among 17 preregistered early-trajectory diagnostics
predicts the final combined test error (best |Spearman| .673). v15 found W0
spectrum non-predictive. This zero-learning v1 asks whether a **multivariate**
linear predictor combining the 17 features generalizes across seeds, using
leave-one-out cross-validation on the 10 frozen `h06_finer_diagnostics_v1`
records. No new training; source checkpoints/records unchanged.

## Frozen data and method

- Source: `~/ARC_Library/ARC_AOS_h06_finer_diagnostics_v1/records/*.json`
  (10 records, sorted by filename; their SHA256 hashes in the local manifest).
- Features (17, exactly as v17): cos_500, cos_1000, cos_mean_early, valA_1000,
  valB_1000, val_ratio_1000, loss_max_1000, loss_var_1000,
  loss_spike_timing_1000, loss_autocorr_1000, loss_final_slope, min_angle_500,
  min_angle_1000, proj_500, proj_1000, sharp_500, sharp_1000.
- Target: final combined test error (mean of TaskA/TaskB test means).
- Standardize features (z-score over all 10). Ridge regression with fixed
  lambda=1.0. **Leave-one-out CV:** for each held-out i, fit on the other 9
  (centering features and target on the training fold), predict i.
- Metrics: LOO Spearman between predictions and targets (ties averaged);
  LOO R² = 1 - SS_res/SS_tot.
- `H06_MV_PREDICTOR_SUPPORTED_EXPLORATORY` iff LOO Spearman >= .7 AND LOO R² >
  0; else `H06_MV_PREDICTOR_NOT_SUPPORTED_EXPLORATORY` (overall verdict).
  Per-feature univariate Spearman also reported descriptively. No threshold
  changes after outcomes.

## Limits

n=10 samples, 17 correlated features, one ridge lambda, one feature set from
one study's records; LOO on n=10 is high variance; exploratory only, not a
confirmed predictor; no new circuit evidence; broad H06/R05/R12/H16/final
targets remain NOT_VERIFIED.

## Artifacts

`src/h06mv_runner.py`, `src/h06mv_verify.py`,
`experiments/h06_mv_predictor_v1/` (manifest, analysis, verification,
README), `reports/H06_MULTIVARIATE_PREDICTOR_V1.md`.
