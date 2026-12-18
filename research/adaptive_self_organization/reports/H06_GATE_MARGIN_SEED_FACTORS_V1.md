# H06/R05/R12 gate-margin and seed-factor analysis v1 — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H06_GATE_MARGIN_SEED_FACTORS_V1.md`; experiment: `../experiments/h06_gate_margin_seed_factors_v1/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** **`H06_EPS02_ROBUSTNESS_V1_SUPPORTED`** (eps .02 both-val 10/10; strict .01 8/10 on ten fresh seeds; both-test 8/10; medians A .0026187/B .0013371/combined .0020098) and **`H06_SEED_FACTOR_NOT_PREDICTIVE_EXPLORATORY`** (best |Spearman rho| of initial-W spectrum features vs combined error = .236). Independent verifier v3 PASS6/6 full replay incl gate checks max diff0; new attempts10; cumulative ledger2,745.

Fresh data seed2026130900, model seeds2026130901–0910 (10 seeds). Balanced joint `0.5 A+0.5 B` on the plain torch core width14/horizon6 (196-param W); both-task validation gate every250 updates with strict .01 plus recorded epsilon .02/.05; arm JOINT_10K (10,000 updates); batch32 lr.001 clip1; CPU single thread/run6 workers. Initial-W spectrum recorded per run.10 runs all ok.

## Results (over 10 seeds)

| Arm | Both-val .01 | Both-val eps .02 | A pass | A mean | B pass | B mean | Both test | Combined | cosAB | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| JOINT_10K | **8/10** | **10/10** | 8/10 | 0.0026187 | 10/10 | 0.0013371 | 8/10 | 0.0020098 | +0.224 | 203.5 |

- eps02 count 10 ≥ 7 → SUPPORTED; seed-factor best |rho| .236 < .7 → NOT PREDICTIVE (exploratory, n=10).
- **Interpretation:** the 10K both-gate result is robust across ten seeds; the strict .01 margin is the only issue (8/10 vs 10/10 at .02). Initial-W gross spectral statistics do not predict outcomes, so seed variance appears trajectory/optimization-driven rather than initialization-scale-driven (exploratory). This sharpens the answer to "is the method slightly wrong?": at this toy scale the joint circuit method works with enough budget, and residual failures are seed-level variance, not a W0-detectable design flaw.
- Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h06gm_verify_v3.py`: **PASS 6/6** (`experiments/h06_gate_margin_seed_factors_v1/verification.json`):10 pre-run text hashes + dataset SHA256 `0b455c93e42b9abf7d007c4fc37eeb22938462e98e492d2aa6ca30459a872d13`; archive21 files/363,141 bytes full hashes;10-run grid all ok; full replay all10 including gate checks matches spectrum/flags/state dicts/metrics/diagnostics max diff0; summary, criteria and ledger(10 new,prior2735,cumulative2745) recomputed.
- Code: `src/h06gm_freeze.py`, `src/h06gm_runner.py`, `src/h06gm_archive_manifest.py`, `src/h06gm_verify.py`, `src/h06gm_verify_v2.py`, `src/h06gm_verify_v3.py`, reused frozen `src/h16_sync_model.py`; config `configs/h06_gate_margin_seed_factors_v1.json`; prereg `preregistration/H06_GATE_MARGIN_SEED_FACTORS_V1.md`; experiment `experiments/h06_gate_margin_seed_factors_v1/`; external archive `~/ARC_Library/ARC_AOS_h06_gate_margin_seed_factors_v1`.
- Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch core width14 horizon6 196 params, 10K updates, 1 arm×10 fresh seeds, 6 parallel CPU workers; spectrum-predictor analysis exploratory n=10; single-neuron ablation/boundary and one-point gradient diagnostics only; verifier replays full training trajectories including gate checks; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
