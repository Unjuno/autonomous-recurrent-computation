# H06/R05/R12 noise-injection seed replication v1 — result report

Date: 2026-12-19 (Asia/Tokyo). Prereg: `../preregistration/H06_NOISE_REPLICATION_V1.md`; experiment: `../experiments/h06_noise_replication_v1/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** **`H06_NOISE_NOT_EXPLAINED_EXPLORATORY`**. With two base seeds × sigma {0,.01,.03,.1} × two replicates, injected gradient noise shifts outcomes far less than the seed-to-seed spread: within-(seed,sigma) replicate std of combined error is 7.5e-6/2.2e-5/7.0e-5 at sigma .01/.03/.1 vs across-seed std 8.2e-4 at sigma0 (ratio ~8.6% at sigma .1 < 50% criterion). Strict both-val 8/16, epsilon .02 16/16. Independent verifier v4 PASS6/6 full replay including recorded noise max diff0; new attempts16; cumulative ledger2,963.

Fresh data seed2026132300, base seeds2026132301–2302, replicates1–2. Balanced joint `0.5 A+0.5 B`, plain torch core width14/horizon6 (196-param W), 10,000 updates, gate every250. Noise `W.grad += sigma*||W.grad||*eps/sqrt(numel)` with a recorded `torch.Generator` seed; at sigma0 replicates identical by construction.16 runs all ok.

## Results

| Quantity | sigma 0 | sigma .01 | sigma .03 | sigma .1 |
|---|---:|---:|---:|---:|
| mean within-seed replicate std | 0.0 | 7.48e-6 | 2.22e-5 | 7.04e-5 |
| across-seed std at sigma0 | 8.22e-4 | — | — | — |
| both-val pass count | 4/4 | 4/4 | 4/4 | 4/4 |
| eps .02 both-val | 4/4 | 4/4 | 4/4 | 4/4 |

- Criterion `max_within_std ≥ 0.5*across_seed_std` false → NOT EXPLAINED (overall).
- **Interpretation:** simple gradient noise at these magnitudes does not reproduce seed variance; combined with previous tiers (W0 spectrum, early statistics, full trajectory/subspace/sharpness, small multivariate, multivariate LOO), the residual variance remains unexplained. A next instrument: full per-step state series or seed replication under different data orders. Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h06nr_verify_v4.py`: **PASS 6/6** (`experiments/h06_noise_replication_v1/verification.json`):10 pre-run text hashes + dataset SHA256 `c4aaea99ed0d28a7ba73102ca96f0b62376e3ff4f3ef5103142d377b35014b7e`; archive33 files/392,431 bytes full hashes;16-run grid all ok; full replay all16 with recorded noise generators matches checkpoints, metrics and diagnostics max diff0; noise group statistics, criteria, verdicts and ledger(16 new,prior2947,cumulative2963) recomputed.
- Code: `src/h06nr_freeze.py`, `src/h06nr_runner.py`, `src/h06nr_runner_v2.py`, `src/h06nr_archive_manifest.py`, `src/h06nr_verify.py`, `.._v2/_v3/_v4`, reused frozen `src/h16_sync_model.py`; config `configs/h06_noise_replication_v1.json`; prereg `preregistration/H06_NOISE_REPLICATION_V1.md`; experiment `experiments/h06_noise_replication_v1/` (incl `superseded_v1_records/`); external archive `~/ARC_Library/ARC_AOS_h06_noise_replication_v1`.
- Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch core width14 horizon6 196 params, 2 base seeds×4 noise levels×2 replicates=16 runs of 10K updates, 6 parallel CPU workers; replicate count 2 makes the variance comparison very coarse and exploratory; single-neuron ablation/boundary and one-point gradient diagnostics only; verifier replays full training trajectories including the recorded noise; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
