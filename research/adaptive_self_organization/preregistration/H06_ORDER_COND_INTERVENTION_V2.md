# H06/R05/R12 order-conditional init intervention v2

Status: fixed before training. Date: 2026-12-19. 24 new learning attempts (6 arms x 4 W seeds); prior ledger 3,299 -> 3,323. User-authorized no-fixed-cap phase.

## Scope

v1 found the order-consistent gradient-subspace rotation causal in both order streams (single alpha 0.5, 2 W seeds). This v2 replicates with four W seeds and an alpha sweep {0.5, 1.0}, and tests whether the aligned-subspace projection of W0 predicts per-seed outcomes within BASE cells.

## Frozen model and protocol

- Fresh data seed 2026134500; W seeds 2026134501..4504.
- JOINT_10K on the plain torch core width14/horizon6 (196-param W), 10,000 updates, gate every 250 (strict .01, epsilon .02), fingerprints every 100.
- Order stream k in {1,2}: minibatch RNG offset (k-1)*7919 applied to training and to the intervention gradient RNG (seed+700000+(k-1)*7919).
- At init, gA,gB from the first minibatch of each task (order RNG); U = top-4 left singular vectors of gA+gB; record `align_proj = ||U^T W0||_F`. For arms `_A050`/`_A100`, W0 <- orthonormalize(W0 + alpha U (U^T W0)) with alpha 0.5/1.0.
- Arms (6x4=24): ORD1_BASE, ORD1_A050, ORD1_A100, ORD2_BASE, ORD2_A050, ORD2_A100.

## Frozen criteria and verdicts

- For each order k: `causal_050_k` iff median(ORDk_A050) < median(ORDk_BASE); `causal_100_k` iff median(ORDk_A100) < median(ORDk_BASE); `robust_k` iff both.
- `H06_ORDER_COND_ALIGNMENT_ROBUST_EXPLORATORY` iff robust_1 and robust_2; else `H06_ORDER_COND_ALIGNMENT_NOT_ROBUST_EXPLORATORY` (one overall verdict).
- Prediction test within BASE runs only (8): Spearman between `align_proj` and final combined error; `H06_ALIGNED_SUBSPACE_PREDICTS_EXPLORATORY` iff |rho| >= .7; else `H06_ALIGNED_SUBSPACE_NOT_PREDICTS_EXPLORATORY`.
- No threshold changes after outcomes.

## Limits

Synthetic two-task quadratic proxy, width14, 6 arms x 4 W seeds, single replicate per cell, 10K updates, 9 parallel CPU workers; two alphas; noisy medians; prediction test n=8; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06oj_freeze.py`, `src/h06oj_runner.py`, `src/h06oj_archive_manifest.py`, `src/h06oj_verify.py`, config `configs/h06_order_cond_intervention_v2.json`, `experiments/h06_order_cond_intervention_v2/`, `reports/H06_ORDER_COND_INTERVENTION_V2.md`.
