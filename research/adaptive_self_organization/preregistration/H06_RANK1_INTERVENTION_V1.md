# H06/R05/R12 rank-one per-direction init intervention v1

Status: fixed before training. Date: 2026-12-19. 20 new learning attempts (10 arms x 2 W seeds); prior ledger 3,323 -> 3,343. User-authorized no-fixed-cap phase.

## Scope

The order-conditional rank-4 alignment rotation was robust and its subspace projection predictive. This v1 decomposes the intervention into rank-one rotations along each of the four top gradient-subspace directions to identify which direction carries the causal effect.

## Frozen model and protocol

- Fresh data seed 2026134600; W seeds 2026134601..4602.
- JOINT_10K on the plain torch core width14/horizon6 (196-param W), 10,000 updates, gate every 250 (strict .01, epsilon .02), fingerprints every 100.
- Order stream k in {1,2}: minibatch RNG offset (k-1)*7919 applied to training and to the intervention gradient RNG (seed+700000+(k-1)*7919).
- At init, gA,gB from the first minibatch of each task (order RNG); U = top-4 left singular vectors of gA+gB; `align_proj = ||U^T W0||_F` recorded. For arms `_Dd` (d=1..4), W0 <- orthonormalize(W0 + 0.5 u_d (u_d^T W0)) with u_d = U[:, d-1].
- Arms (10x2=20): ORD1_BASE, ORD1_D1..D4, ORD2_BASE, ORD2_D1..D4.

## Frozen criteria and verdicts

- For each direction d: `causal_d` iff median(ORD1_Dd) < median(ORD1_BASE) AND median(ORD2_Dd) < median(ORD2_BASE).
- `H06_RANK1_DIRECTION_IDENTIFIED_EXPLORATORY` iff at least one d has causal_d; else `H06_RANK1_NO_DIRECTION_IDENTIFIED_EXPLORATORY` (overall verdict). Causal directions reported.
- No threshold changes after outcomes.

## Limits

Synthetic two-task quadratic proxy, width14, 10 arms x 2 W seeds, single replicate per cell, 10K updates, 9 parallel CPU workers; single alpha; noisy medians; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06ok_freeze.py`, `src/h06ok_runner.py`, `src/h06ok_archive_manifest.py`, `src/h06ok_verify.py`, config `configs/h06_rank1_intervention_v1.json`, `experiments/h06_rank1_intervention_v1/`, `reports/H06_RANK1_INTERVENTION_V1.md`.
