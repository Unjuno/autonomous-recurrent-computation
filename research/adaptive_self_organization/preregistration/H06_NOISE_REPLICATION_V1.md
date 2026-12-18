# H06/R05/R12 noise-injection seed replication v1: is residual seed variance optimization stochasticity? — preregistration

Status: fixed before training. Date 2026-12-19 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**16** (8 arms ×2 base seeds); prior cumulative ledger2,947 -> **2,963**
(no fixed cap).

## Scope

Three instrumentation tiers (W0 spectrum, coarse/full loss trajectory,
subspace angles, sharpness, multivariate) failed to explain seed variance, so
this v1 uses a different instrument: **controlled noise injection with
replication**. For two base seeds it injects Gaussian noise into the W
gradient at each update, scaled to the gradient norm (sigma in {0,.01,.03,.1}),
with two independent noise replicates per (seed,sigma). If replicate spread at
some sigma reproduces the across-seed spread at sigma=0, the residual seed
variance is consistent with optimization-path stochasticity. Synthetic proxy
only; no broad H06/R05/R12/H16/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026132300`; base seeds `2026132301..2302`; replicates 1–2.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  TaskA order_easy `[0.5u,0.5v,0.25(u+v)]` at steps2/4/6; TaskB static mixer
  `[[0.9,-0.25,0.15],[0.3,1.0,-0.2],[-0.1,0.2,0.95]]`.
- Plain ARC-style torch core width14, horizon6, fixed readout, task-channel
  input, 196-param W; balanced joint `0.5 A+0.5 B`; Adam lr0.001, batch32,
  clip1.0; both-task validation gate every 250 updates; 10,000 updates.
- Noise: after backward, `W.grad <- W.grad + sigma*||W.grad||*eps/sqrt(numel)`,
  `eps = torch.randn(shape, generator=noise_gen)` with
  `noise_gen = torch.Generator().manual_seed(noise_seed)` and
  `noise_seed = seed + 100000 + rep*101 + sigma_index*10007` (recorded).
- Arms (8×2=16): `S000_R1`,`S000_R2`,`S001_R1`,`S001_R2`,`S003_R1`,`S003_R2`,
  `S010_R1`,`S010_R2` (sigma 0/.01/.03/.1; replicate 1/2). At sigma=0 the two
  replicates are identical by construction (no RNG consumed).
- Records: final A/B val/test NMSE/pass/means, combined, both pass, sigma,
  replicate, noise seed, diagnostics, checkpoints, CPU.

## Frozen criteria and verdicts

- Group runs by (base seed, sigma) across replicates. `within_std(sigma)` =
  mean over base seeds of the population std of combined test error across the
  two replicates. `across_seed_std_0` = population std of combined error
  across the two base seeds at sigma=0.
- `noise_explains_seed_variance` iff max over sigma>0 of within_std(sigma) >=
  0.5*across_seed_std_0 -> `H06_NOISE_EXPLAINS_SEED_VARIANCE_EXPLORATORY`;
  else `H06_NOISE_NOT_EXPLAINED_EXPLORATORY`. Overall verdict equals this
  exploratory verdict. Also reported: per-sigma combined medians, both-val
  pass counts, strict/epsilon counts, and per-run values. No threshold changes
  after outcomes.

## Limits

Synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch
core width14 horizon6 196 params, 2 base seeds ×4 noise levels ×2 replicates =
16 runs of 10K updates, 6 parallel CPU workers; replicate count 2 gives a very
coarse variance estimate and the comparison is exploratory; single-neuron
ablation/boundary and one-point gradient diagnostics only; verifier replays
full training trajectories including the recorded noise. No full circuit
equivalence, cumulative-capability proof, language/KV-cache/scaled
architecture, biological validation or economic movement cost; broad
H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06nr_freeze.py`, `src/h06nr_runner.py`,
`src/h06nr_archive_manifest.py`, `src/h06nr_verify.py`,
config `configs/h06_noise_replication_v1.json`,
`experiments/h06_noise_replication_v1/`,
`reports/H06_NOISE_REPLICATION_V1.md`.
