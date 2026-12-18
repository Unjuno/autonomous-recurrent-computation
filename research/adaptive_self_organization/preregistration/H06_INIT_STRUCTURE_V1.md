# H06/R05/R12 init-structure v1: is the initialization effect carried by W0 orientation beyond its spectrum?

Status: fixed before training. Date 2026-12-19. 12 new learning attempts (4 variants x 3 seeds); prior ledger 3,191 -> 3,203. User-authorized no-fixed-cap phase.

## Scope

The order x init factorial attributed ~86% of seed variance to initialization, yet W0 singular-value statistics were not predictive. The initial W is an orthogonal matrix (QR), i.e. its spectrum is flat (all singular values 1), so any structure beyond the spectrum IS its orientation. This v1 directly perturbs the orientation while preserving the spectrum exactly (orthogonal similarity, readout-pair permutation, both) and measures the outcome effect.

## Frozen model and protocol

- Fresh data seed 2026133800; model seeds 2026133801..3803.
- JOINT_10K on the plain torch core width14/horizon6 (196-param W), 10,000 updates, both-task validation gate every 250 (strict .01, epsilon .02), fingerprints every 100.
- Base W0 = initial_w(14, seed) (QR orthogonal). Variants by arm:
  - BASE: W0.
  - RANDOM_ORTHO: W0 <- Q W0 with Q = QR of rng(seed+555000) normal (orthogonal; spectrum unchanged).
  - READOUT_PERM: W0 <- P W0 P^T with P the permutation swapping indices (0,12) and (1,13) (similarity; spectrum unchanged; readout pair moves).
  - RANDOM_ORTHO_PERM: both, in that order.
- Arms (4x3=12); model seeds are the three seeds.

## Frozen criteria and verdicts

- Two-way decomposition of final combined error over (seed, variant): SS_variant, SS_seed, SS_res, SS_tot and eta^2 values (same formulas as the factorial study, rows=seed, columns=variant).
- `H06_ORIENTATION_DRIVEN_EXPLORATORY` iff eta2_variant >= .5; `H06_SEED_DRIVEN_EXPLORATORY` iff eta2_seed >= .5 and > eta2_variant; else `H06_VARIANCE_UNEXPLAINED_EXPLORATORY` (overall verdict).
- Per-cell combined values, strict/epsilon pass counts reported. No threshold changes after outcomes.

## Limits

Synthetic two-task quadratic proxy, width14, 3 seeds x 4 orientation variants, single replicate per cell, 10K updates, 9 parallel CPU workers; eta^2 from single-replicate cells is noisy; only two kinds of orientation change are tested; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06is_freeze.py`, `src/h06is_runner.py`, `src/h06is_archive_manifest.py`, `src/h06is_verify.py`, config `configs/h06_init_structure_v1.json`, `experiments/h06_init_structure_v1/`, `reports/H06_INIT_STRUCTURE_V1.md`.
