# H06/R05/R12 seed-variance study v2 (20 seeds, 3-feature subset) — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H06_SEED_VARIANCE_V2.md`; experiment: `../experiments/h06_seed_variance_v2/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H06_MULTIVARIATE_3FEAT_NOT_SUPPORTED_EXPLORATORY`**; **`H06_UNIVARIATE_PREDICTOR_NOT_FOUND_EXPLORATORY`**. With 20 seeds the preregistered 3-feature LOO ridge still fails (rho .224, R² −.033) and no univariate feature reaches .7 (best loss_max_1000 .620). Strict both-val 14/20, epsilon .02 19/20; medians A .0030516, B .001655, combined .002255; pass seeds .001969 vs fail .003748. Independent verifier v2 PASS6/6 full replay max diff0; new attempts20; cumulative ledger2,818.

Fresh data seed2026131400, model seeds2026131401–1420. Balanced joint `0.5 A+0.5 B`, plain torch core width14/horizon6 (196-param W), 10,000 updates, gate every250; trajectory probes every500 and full loss series as v17.20 runs all ok.

## Results (over 20 seeds)

| Arm | Both-val .01 | Both-val eps .02 | A pass | A mean | B pass | B mean | Combined | cosAB | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| JOINT_10K | **14/20** | **19/20** | 15/20 | 0.0030516 | 20/20 | 0.001655 | 0.002255 | +0.235 | 194.5 |

- Top univariate rho: loss_max_1000 .620, valB_1000 .579, loss_final_slope −.516, min_angle_1000 −.392; the v17 top feature (autocorrelation −.673) is no longer top → unstable ranking, none ≥ .7.
- 3-feature LOO (subset fixed from v17): rho .224, R² −.033 → not supported.
- **Interpretation:** doubling seeds does not make the multivariate predictor generalize; the descriptive pass/fail gap persists but is not captured by recorded early features. Residual seed variance is likely optimization-path stochasticity; better instrumentation (full per-step state, noise-injection replication) would be a separate preregistered study. Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h06sv_verify_v2.py`: **PASS 6/6** (`experiments/h06_seed_variance_v2/verification.json`):10 pre-run text hashes + dataset SHA256 `466eefa9e5f838b0fcd97fe6b447c45cc356dc90c18dab842aefddace61906d8`; archive41 files/5,936,321 bytes full hashes;20-run grid all ok; full replay all20 matches recorded values max diff0; summary, criteria, verdicts and ledger(20 new,prior2798,cumulative2818) recomputed.
- Code: `src/h06sv_freeze.py`, `src/h06sv_runner.py`, `src/h06sv_archive_manifest.py`, `src/h06sv_verify.py`, `src/h06sv_verify_v2.py`, reused frozen `src/h16_sync_model.py`; config `configs/h06_seed_variance_v2.json`; prereg `preregistration/H06_SEED_VARIANCE_V2.md`; experiment `experiments/h06_seed_variance_v2/`; external archive `~/ARC_Library/ARC_AOS_h06_seed_variance_v2`.
- Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch core width14 horizon6 196 params, 10K updates, 1 arm×20 fresh seeds, 6 parallel CPU workers; feature subset selected from prior v17 data (exploratory by construction); LOO at n=20 still moderate variance; probes at 20 points; single-neuron ablation/boundary diagnostics only; verifier replays full training trajectories; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
