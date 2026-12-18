# H06/R05/R12 finer-instrumentation predictor study v1 — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H06_FINER_DIAGNOSTICS_V1.md`; experiment: `../experiments/h06_finer_diagnostics_v1/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** **`H06_FINE_DIAGNOSTIC_PREDICTOR_NOT_FOUND_EXPLORATORY`** (best |Spearman rho| = .673 for lag-1 loss autocorrelation; criterion .7). Strict both-val 7/10, epsilon .02 10/10; medians A .0027282, B .0015087, combined .0024525; pass seeds combined mean .002038 vs fail .004170. Independent verifier v2 PASS6/6 full replay incl probes/sharpness/gate checks max diff0; new attempts10; cumulative ledger2,765.

Fresh data seed2026131100, model seeds2026131101–1110. Balanced joint `0.5 A+0.5 B`, plain torch core width14/horizon6 (196-param W), 10,000 updates, gate every250; every500 updates record separate-task gradient cosine, top-4 principal angles/projection and a 2-iteration deterministic Hessian sharpness proxy; full 10,000-step loss series stored.10 runs all ok.

## Results (over 10 seeds)

| Arm | Both-val .01 | Both-val eps .02 | A pass | A mean | B pass | B mean | Combined | cosAB | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| JOINT_10K | **7/10** | **10/10** | 8/10 | 0.0027282 | 9/10 | 0.0015087 | 0.0024525 | +0.232 | 200.7 |

- Rhos vs combined error: loss_autocorr_1000 −.673, loss_final_slope −.539, proj_500 .491, sharp_500 .442, valB_1000 .406, loss_var_1000 −.382, cos_mean_early −.345, sharp_1000 .321, val_ratio −.309, valA_1000 .297, min_angle_1000 −.224, cos_1000 −.212, loss_max_1000 −.091, spike_timing .057, proj_1000 −.042, cos_500 .018. None ≥ .7 → NOT FOUND (exploratory).
- **Interpretation:** three instrumentation tiers (W0 spectrum, coarse trajectory, full loss series + subspace angles + sharpness) still yield no single cheap predictor crossing .7; the strongest signals are loss-series shape, not gradient geometry. The descriptive pass/fail gap persists. Next: multivariate predictor with cross-validation, exact top Hessian eigenvalue, per-neuron subspace angles, epsilon-margin correlation, replay capacity. Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h06fd_verify_v2.py`: **PASS 6/6** (`experiments/h06_finer_diagnostics_v1/verification.json`):10 pre-run text hashes + dataset SHA256 `ee73d2b2d29f4e732151a7607c0f3f39c4b95a821abd55cc7d492c76b34d3adc`; archive21 files/3,120,366 bytes full hashes;10-run grid all ok; full replay all10 including probes, sharpness and full loss series matches recorded values max diff0; summary, criteria, verdicts and ledger(10 new,prior2755,cumulative2765) recomputed.
- Code: `src/h06fd_freeze.py`, `src/h06fd_runner.py`, `src/h06fd_runner_v2.py`, `src/h06fd_archive_manifest.py`, `src/h06fd_verify.py`, `src/h06fd_verify_v2.py`, reused frozen `src/h16_sync_model.py`; config `configs/h06_finer_diagnostics_v1.json`; prereg `preregistration/H06_FINER_DIAGNOSTICS_V1.md`; experiment `experiments/h06_finer_diagnostics_v1/`; external archive `~/ARC_Library/ARC_AOS_h06_finer_diagnostics_v1`.
- Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch core width14 horizon6 196 params, 10K updates, 1 arm×10 fresh seeds, 6 parallel CPU workers; predictor analysis exploratory n=10; probes at 20 points; sharpness proxy is a 2-iteration deterministic HVP estimate, not an exact eigenvalue; single-neuron ablation/boundary diagnostics only; verifier replays full training trajectories; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
