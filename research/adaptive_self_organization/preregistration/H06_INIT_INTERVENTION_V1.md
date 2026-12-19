# H06/R05/R12 init-intervention v1: causal test of gradient-aligned initialization directions

Status: fixed before training. Date: 2026-12-19. 12 new learning attempts (4 arms x 3 seeds); prior ledger 3,203 -> 3,215. User-authorized no-fixed-cap phase.

## Scope

The init effect is real (eta^2 .861) but not explained by W0 spectrum, coarse orientation, coordinate alignment or W0 gradient geometry (best |rho| .615). This v1 intervenes causally: it rotates W0 toward (+) or away (-) from the top-4 subspace of the TaskA+TaskB gradient at W0, or toward a random 4-dim subspace (control), re-orthonormalizes, and trains. If the aligned arm beats both base and random-plus, the alignment is causal.

## Frozen model and protocol

- Fresh data seed 2026133900; model seeds 2026133901..3903.
- JOINT_10K on the plain torch core width14/horizon6 (196-param W), 10,000 updates, gate every 250 (strict .01, epsilon .02), fingerprints every 100.
- Intervention at init (after W0 and before training): compute gA, gB at W0 on full task train sets; U = top-4 left singular vectors of gA+gB; for RANDOM_PLUS replace U by a QR of rng(seed+777) normal; W0 <- orthonormalize(W0 + alpha * U (U^T W0)) with alpha=+0.5 (PLUS) or -0.5 (MINUS).
- Arms (4x3=12): BASE (no intervention), ALIGN_PLUS, ALIGN_MINUS, RANDOM_PLUS.

## Frozen criteria and verdicts

- Two-way decomposition of final combined error over (seed, arm): eta^2 seed, variant, residual (same formulas as earlier).
- `alignment_causal` iff median combined(ALIGN_PLUS) < median combined(BASE) AND < median combined(RANDOM_PLUS).
- `H06_ALIGNMENT_CAUSAL_EXPLORATORY` iff alignment_causal; else `H06_ALIGNMENT_NOT_CAUSAL_EXPLORATORY` (overall verdict).
- Also reported: eta^2 values, per-cell values, strict/epsilon pass counts. No threshold changes after outcomes.

## Limits

Synthetic two-task quadratic proxy, width14, 3 seeds x 4 arms, single replicate per cell, 10K updates, 9 parallel CPU workers; alpha is a single fixed strength; eta^2 noisy; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06ii_freeze.py`, `src/h06ii_runner.py`, `src/h06ii_archive_manifest.py`, `src/h06ii_verify.py`, config `configs/h06_init_intervention_v1.json`, `experiments/h06_init_intervention_v1/`, `reports/H06_INIT_INTERVENTION_V1.md`.
