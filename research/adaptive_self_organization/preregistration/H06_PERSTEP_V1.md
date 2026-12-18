# H06/R05/R12 per-step state-series instrumentation v1 for residual seed variance

Status: fixed before training. Date 2026-12-19. 10 new learning attempts (1 arm x 10 fresh seeds); prior ledger 3,161 -> 3,171. User-authorized no-fixed-cap phase.

## Scope

Seven instrument families (W0 spectrum, coarse/full loss trajectory, subspace angles, sharpness, univariate/multivariate LOO, injected gradient noise) failed to explain residual seed variance. This v1 records a **per-step state fingerprint** every 100 updates - [minibatch loss, ||W||_F, top singular value, 4th singular value, trace(W), norm and mean of the model outputs on the fixed taskA probe batch] - and tests whether the step-1,000 fingerprint predicts the final combined test error.

## Frozen model and protocol

- Fresh data seed 2026133500; model seeds 2026133501..3510 (10 seeds).
- JOINT_10K: balanced joint 0.5 A+0.5 B every update on the plain torch core width14/horizon6 (196-param W), 10,000 updates, both-task validation gate every 250 (strict .01, epsilon .02 recorded).
- Fingerprint every 100 updates (100 points): loss, fro_norm, sv1, sv4, trace, probe_h_norm, probe_h_mean, 
- Records: final A/B val/test NMSE/pass/means, combined, epsilon flags, fingerprint series, checkpoint, CPU.

## Frozen criteria and verdicts

- Preregistered features at step 1,000: sv1_1000, sv4_1000, trace_1000, outA_norm_1000, loss_1000.
- Z-scored, ridge lambda1.0, leave-one-out CV over 10 seeds predicting final combined test error; LOO Spearman and R².
- `H06_PERSTEP_PREDICTOR_FOUND_EXPLORATORY` iff LOO Spearman >= .7 AND R² > 0; else `H06_PERSTEP_PREDICTOR_NOT_FOUND_EXPLORATORY` (overall verdict).
- Strict/epsilon pass counts and medians reported. No threshold changes after outcomes.

## Limits

Synthetic two-task quadratic proxy, width14, 10 seeds, 10K updates, 9 parallel CPU workers; n=10 LOO is high variance; fingerprints are 7 scalars at 100 points, not the full state tensor; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06xs_freeze.py`, `src/h06xs_runner.py`, `src/h06xs_archive_manifest.py`, `src/h06xs_verify.py`, config `configs/h06_perstep_v1.json`, `experiments/h06_perstep_v1/`, `reports/H06_PERSTEP_V1.md`.
