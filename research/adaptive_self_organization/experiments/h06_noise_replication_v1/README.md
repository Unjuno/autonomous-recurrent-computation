# H06/R05/R12 noise-injection seed replication v1

Status: **COMPLETE — `H06_NOISE_NOT_EXPLAINED_EXPLORATORY`. Two base seeds × sigma {0,.01,.03,.1} × two replicates (16 runs): injected gradient noise perturbs outcomes (within-(seed,sigma) replicate std rises 0 at sigma0 to 7.5e-6 / 2.2e-5 / 7.0e-5 at sigma .01/.03/.1), but even at sigma .1 it is only ~8.6% of the across-seed spread of combined error at sigma0 (8.2e-4). So simple optimization-path gradient noise at these levels does not reproduce the residual seed variance; most of it comes from something else (initialization has already been ruled out as a gross-spectrum effect, and early statistics do not predict it). Strict both-val pass 8/16, epsilon .02 16/16. Independent verifier v4 PASS 6/6 full training replay including recorded noise max diff 0.** New learning attempts **16** (8 arms ×2 base seeds); cumulative ledger **2,963** under user-authorized no-fixed-cap phase.

Fresh data seed `2026132300`, base seeds `2026132301–2302`, replicates 1–2. Balanced joint `0.5 A+0.5 B` on the plain torch core width14/horizon6 (196-param W), 10,000 updates, gate every 250. Noise `eps=torch.randn(..., generator=noise_gen)` with `noise_seed = seed + 100000 + rep*101 + sigma_index*10007`, `W.grad += sigma*||W.grad||*eps/sqrt(numel)`. At sigma0 replicates are identical by construction (no RNG consumed). 16 runs all `ok`.

## Results

| Quantity | sigma 0 | sigma .01 | sigma .03 | sigma .1 |
|---|---:|---:|---:|---:|
| mean within-seed replicate std of combined | 0.0 | 7.48e-6 | 2.22e-5 | 7.04e-5 |
| across-seed std at sigma0 | 8.22e-4 | — | — | — |
| both-val pass count | 4/4 | 4/4 | 4/4 | 4/4 |
| eps .02 both-val | 4/4 | 4/4 | 4/4 | 4/4 |

- **Frozen criterion:** `max_within_std (7.04e-5) >= 0.5 * across_seed_std_sigma0 (4.11e-4)` is false → `H06_NOISE_NOT_EXPLAINED_EXPLORATORY` (overall).
- **Interpretation:** gradient noise of these magnitudes shifts final error far less than the seed-to-seed difference, so residual seed variance is not explained by plain optimization noise. Combined with v15/v16/v17/v20, the variance is not captured by W0 gross spectrum, early statistics, full loss series/subspace/sharpness, small multivariate predictors, or injected gradient noise. A next instrument would need per-step state series or seed-replication under different data orders. Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.
- **Preserved failures:** `attempt1_runner_error.txt` (v1 runner lacked sigma/noise/record code; v2 added it and old records were superseded), `attempt2_verify_error.txt` (records vs recs), `attempt3_verify_error.txt` (run-count literal). Superseded v1 records kept in `superseded_v1_records/`.

## Verification and limits

Independent verifier `h06nr_verify_v4.py`: **PASS 6/6**. Pre-run manifest10 text hashes+dataset SHA256 `c4aaea99ed0d28a7ba73102ca96f0b62376e3ff4f3ef5103142d377b35014b7e`; archive33 files / 392,431 bytes full hashes (data1, records16, checkpoints16); 16-run grid all `ok`; verifier replays every run for 10,000 updates with the recorded noise generator per arm and matches checkpoints, metrics and diagnostics max diff0; noise group statistics, criteria, verdicts and ledger(16 new, prior2947, cumulative2963) recomputed. Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch core width14 horizon6 196 params, 2 base seeds×4 noise levels×2 replicates=16 runs of 10K updates, 6 parallel CPU workers; replicate count 2 makes the variance comparison very coarse and exploratory; single-neuron ablation/boundary and one-point gradient diagnostics only; verifier replays full training trajectories including the recorded noise; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
