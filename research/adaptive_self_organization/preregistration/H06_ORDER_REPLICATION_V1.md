# H06/R05/R12 data-order seed replication v1

Status: fixed before training. Date 2026-12-19. 8 new learning attempts (4 order arms x 2 W seeds); prior ledger 3,171 -> 3,179. User-authorized no-fixed-cap phase.

## Scope

Every instrument so far failed to explain residual seed variance. This v1 tests whether the variance is driven by the **minibatch order**: it fixes the initial W per seed and varies only the minibatch RNG stream across four order arms, then compares the within-W order spread with the across-W spread at the canonical order.

## Frozen model and protocol

- Fresh data seed 2026133600; W seeds 2026133601..3602; order arms ORD_1..ORD_4 with order offset `(k-1)*7919` added to the minibatch RNG seed.
- JOINT_10K: balanced joint 0.5 A+0.5 B every update on the plain torch core width14/horizon6 (196-param W), 10,000 updates, both-task validation gate every 250 (strict .01, epsilon .02 recorded); fingerprints every 100 updates as in the per-step study.
- Arms (4x2=8): ORD_1 (canonical), ORD_2, ORD_3, ORD_4; model seeds are the two W seeds. Only the minibatch RNG seed differs across arms.

## Frozen criteria and verdicts

- For each W seed: population std of final combined test error across the four order arms (`within_w_std`). Across-W std at ORD_1 (`across_w_std`).
- `order_driven` iff mean(within_w_std) >= 0.5 * across_w_std -> `H06_ORDER_DRIVEN_EXPLORATORY`; else `H06_ORDER_NOT_DRIVEN_EXPLORATORY` (overall verdict).
- Also reported: per-arm combined medians, strict/epsilon pass counts.
- No threshold changes after outcomes.

## Limits

Synthetic two-task quadratic proxy, width14, 2 W seeds x 4 orders, 10K updates, 9 parallel CPU workers; 2 replicates per condition gives a very coarse variance estimate; exploratory only; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06o_freeze.py`, `src/h06o_runner.py`, `src/h06o_archive_manifest.py`, `src/h06o_verify.py`, config `configs/h06_order_replication_v1.json`, `experiments/h06_order_replication_v1/`, `reports/H06_ORDER_REPLICATION_V1.md`.
