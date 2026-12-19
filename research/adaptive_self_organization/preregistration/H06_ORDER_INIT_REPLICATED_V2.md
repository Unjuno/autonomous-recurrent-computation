# H06/R05/R12 order x init replicated v2 (4 W seeds x 3 orders x 2 replicates)

Status: fixed before training. Date: 2026-12-19. 24 new learning attempts; prior ledger 3,263 -> 3,287. User-authorized no-fixed-cap phase.

## Scope

The v1 replicated factorial (2 W seeds x 3 orders x 2 replicates) split the earlier residual into init x order interaction (.484) plus small pure noise (.037) with init .462 (H06_MIXED_EXPLORATORY). This v2 doubles the W-seed count to four (24 runs) to firm that decomposition, on fresh data and seeds, with the same JOINT_10K protocol.

## Frozen model and protocol

- Fresh data seed 2026134300; W seeds 2026134301..4304; order streams ORD_1..3 (RNG offsets (k-1)*7919) x replicates R1..R2 (+104729).
- JOINT_10K on the plain torch core width14/horizon6 (196-param W), 10,000 updates, gate every 250 (strict .01, epsilon .02), fingerprints every 100.
- Arms (6x4=24): ORD_1_R1, ORD_1_R2, ORD_2_R1, ORD_2_R2, ORD_3_R1, ORD_3_R2; model seeds are the four W seeds.

## Frozen criteria and verdicts

- Two-way-plus-replicate decomposition over (W seed x order stream) with 2 replicates: SS init, SS order, SS interaction, SS pure error, SS total; eta^2 for each.
- `H06_INTERACTION_DOMINANT_EXPLORATORY` iff eta2_interaction >= .5; `H06_NOISE_DOMINANT_EXPLORATORY` iff eta2_pure >= .5; else `H06_MIXED_EXPLORATORY` (overall verdict). Compare descriptively with v1.
- Per-cell values and strict/epsilon pass counts reported. No threshold changes after outcomes.

## Limits

Synthetic two-task quadratic proxy, width14, 4 W seeds x 3 orders x 2 replicates, 10K updates each, 9 parallel CPU workers; interaction estimate still coarse; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06os_freeze.py`, `src/h06os_runner.py`, `src/h06os_archive_manifest.py`, `src/h06os_verify.py`, config `configs/h06_order_init_replicated_v2.json`, `experiments/h06_order_init_replicated_v2/`, `reports/H06_ORDER_INIT_REPLICATED_V2.md`.
