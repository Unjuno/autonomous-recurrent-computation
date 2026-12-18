# H06/R05/R12 trajectory-level predictor study v1 — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H06_TRAJECTORY_PREDICTORS_V1.md`; experiment: `../experiments/h06_trajectory_predictors_v1/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** **`H06_TRAJECTORY_PREDICTOR_NOT_FOUND_EXPLORATORY`** (best |Spearman rho| = .515 for early loss variance; criterion .7). Strict both-val 7/10, epsilon .02 10/10; medians A .0029759, B .0013352, combined .0019996; passing seeds combined mean .001799 vs failing .003761. Independent verifier v2 PASS6/6 full replay including trajectory probes max diff0; new attempts10; cumulative ledger2,755.

Fresh data seed2026131000, model seeds2026131001–1010. Balanced joint `0.5 A+0.5 B`, plain torch core width14/horizon6 (196-param W), 10,000 updates, gate every250; every500 updates record separate-task gradient cosine and validation means; first1,000 minibatch losses give variance and 3-sigma spike count.10 runs all ok.

## Results (over 10 seeds)

| Arm | Both-val .01 | Both-val eps .02 | A pass | A mean | B pass | B mean | Both test | Combined | cosAB | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| JOINT_10K | **7/10** | **10/10** | 9/10 | 0.0029759 | 10/10 | 0.0013352 | 9/10 | 0.0019996 | +0.158 | 194.4 |

- Early-feature Spearman vs combined error: cos_500 .091, cos_1000 −.261, cos_mean_early −.370, valA_1000 .248, valB_1000 .455, val_ratio_1000 −.103, spike count −.128, loss_var_1000 **−.515**. None ≥ .7 → NOT FOUND (exploratory).
- **Interpretation:** early gradient alignment, validation losses and loss spikes do not reliably predict seed outcomes; combined with v15 (W0 spectrum not predictive), the residual seed variance remains unexplained by cheap statistics. Next: per-step loss series and spike timing, subspace angles over time, curvature proxies, epsilon-margin correlation, replay capacity. Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h06tp_verify_v2.py`: **PASS 6/6** (`experiments/h06_trajectory_predictors_v1/verification.json`):10 pre-run text hashes + dataset SHA256 `456d3ceb12ec5cbaed891e4a2f5f93237f09ff8a24e183e213df8b04d9591beb`; archive21 files/393,831 bytes full hashes;10-run grid all ok; full replay all10 including probes and gate checks matches recorded values max diff0; summary, criteria, verdicts and ledger(10 new,prior2745,cumulative2755) recomputed.
- Code: `src/h06tp_freeze.py`, `src/h06tp_runner.py`, `src/h06tp_runner_v2.py`, `src/h06tp_archive_manifest.py`, `src/h06tp_verify.py`, `src/h06tp_verify_v2.py`, reused frozen `src/h16_sync_model.py`; config `configs/h06_trajectory_predictors_v1.json`; prereg `preregistration/H06_TRAJECTORY_PREDICTORS_V1.md`; experiment `experiments/h06_trajectory_predictors_v1/`; external archive `~/ARC_Library/ARC_AOS_h06_trajectory_predictors_v1`.
- Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch core width14 horizon6 196 params, 10K updates, 1 arm×10 fresh seeds, 6 parallel CPU workers; predictor analysis exploratory n=10; trajectory probes at 20 points only; single-neuron ablation/boundary and one-point gradient diagnostics only; verifier replays full training trajectories including probes and gate checks; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
