# H06/R05/R12 gate-margin (epsilon 0.02) preregistered criterion and seed-factor analysis v1 — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**10** (1 arm ×10 fresh seeds); prior cumulative ledger2,735 -> **2,745**
(no fixed cap).

## Scope

v14 showed at strict gate .01 only 2/4 seeds reached both validation gates at
10K joint updates, while at epsilon .02 all 4/4 did. This v1 preregisters the
epsilon .02 margin criterion as the primary quantity on **ten fresh seeds**
(same frozen circuit, 10K joint), and analyzes whether cheap seed factors of
the deterministic initial W (spectrum: Frobenius norm, spectral norm,
condition number, stable rank, maximum absolute eigenvalue) predict the final
combined test error via Spearman rank correlation (exploratory). Synthetic
proxy only; no broad H06/R05/R12/H16/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026130900`; model seeds `2026130901..0910` (10 seeds).
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  TaskA order_easy `[0.5u,0.5v,0.25(u+v)]` at read steps2/4/6; TaskB static
  mixer `[[0.95,0.1,-0.2],[-0.15,1.0,0.3],[0.25,-0.25,0.9]]`.
- Plain ARC-style torch core width14, horizon6, fixed readout, task-channel
  input, 196-param W; balanced joint `0.5 A+0.5 B` every update; Adam lr0.001,
  batch32, clip1.0; both-task validation gate checked every 250 updates with
  strict .01 and recorded epsilon .02/.05 flags; single arm `JOINT_10K`
  (10,000 updates); CPU single thread per run (6 parallel workers).
- Initial-W spectrum recorded per run before training (deterministic QR init
  from the seed): fro_norm, spectral_norm, condition_number, stable_rank,
  max_abs_eigenvalue.
- Records: updates run, first both-gate update, final both-val pass, A/B val/
  test NMSE/pass/means, combined, epsilon flags, initial spectrum,
  diagnostics, checkpoint, CPU.

## Frozen criteria and verdicts

- `eps02_both_val_count` = number of the 10 seeds whose final both-task
  validation passes at epsilon .02; `strict01_both_val_count` at .01.
- `H06_EPS02_ROBUSTNESS_V1_SUPPORTED` iff `eps02_both_val_count >= 7` (of 10);
  else `_NOT_SUPPORTED`. This is the overall verdict.
- Exploratory seed-factor test: Spearman rho between each spectrum feature and
  final combined test error across the 10 runs (ties averaged). `best_abs_rho`
  = max |rho|. `H06_SEED_FACTOR_PREDICTIVE_EXPLORATORY` iff best_abs_rho >= .7;
  else `H06_SEED_FACTOR_NOT_PREDICTIVE_EXPLORATORY`. This is explicitly
  exploratory (n=10) and not a confirmed predictor.
- Strict .01 count, median combined error, A/B pass counts and CPU reported.
  No threshold changes after outcomes.

## Limits

Synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch
core width14 horizon6 196 params, 10K updates, 1 arm×10 fresh seeds, 6
parallel CPU workers; spectrum-predictor analysis is exploratory with n=10;
single-neuron ablation/boundary and one-point gradient diagnostics only;
verifier replays full training trajectories including gate checks; no full
circuit equivalence, cumulative-capability proof, language/KV-cache/scaled
architecture, biological validation or economic movement cost; broad
H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06gm_freeze.py`, `src/h06gm_runner.py`,
`src/h06gm_archive_manifest.py`, `src/h06gm_verify.py`,
config `configs/h06_gate_margin_seed_factors_v1.json`,
`experiments/h06_gate_margin_seed_factors_v1/`,
`reports/H06_GATE_MARGIN_SEED_FACTORS_V1.md`.
