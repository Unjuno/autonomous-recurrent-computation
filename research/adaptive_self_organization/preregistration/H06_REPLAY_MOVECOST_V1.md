# H06/R05/R12 replay + movement-cost combination v1 (three tasks, width 28)

Status: fixed before training. Date: 2026-12-19. 12 new learning attempts (4 arms x 3 seeds); prior ledger 3,227 -> 3,239. User-authorized no-fixed-cap phase.

## Scope

The 2:1 replay schedule was supported on multi-task retention, and an earlier strict L1 movement-cost penalty was negative on two tasks. This v1 asks whether the supported replay schedule and an L1 movement-cost penalty combine: does movement cost add to 2:1 replay on the three-task width-28 protocol?

## Frozen model and protocol

- Fresh data seed 2026134100; model seeds 2026134101..4103.
- Three quadratic-basis tasks A->B->C at 2,000 updates each (10 blocks x200) after Phase1; width 28 torch core (readout pair h[12],h[13]); gate .01; lr .001; batch32; clip1; 9 parallel workers.
- Movement cost: W_pre fixed after Phase1; from Phase2 on, W gradient gets `mu*sign(W-W_pre)/(width^2)` with mu=0.5 for movement arms.
- Arms (4x3=12): REPLAY_FIXED (r=1 every block), RATIO_2_1 (A x2 in Phase2; A x2,B x1 in Phase3, averaged), MOVE_COST (r=0, mu=.5), RATIO_2_1_MOVE (RATIO_2_1 draws plus mu=.5).

## Frozen criteria and verdicts

- Summary per arm over3 seeds: A/B/C test pass counts, all-three pass count, medians A/B/C/combined test means, movement L1, replay-on fraction, CPU.
- `movement_adds` iff median combined(RATIO_2_1_MOVE) < median combined(RATIO_2_1) AND all-three pass count(RATIO_2_1_MOVE) >= all-three pass count(RATIO_2_1).
- `H06_REPLAY_MOVECOST_V1_SUPPORTED` iff movement_adds; else `_NOT_SUPPORTED` (overall verdict). Descriptive comparisons vs REPLAY_FIXED and MOVE_COST reported. No threshold changes after outcomes.

## Limits

Synthetic three-task quadratic proxy, width28, 4 arms x 3 seeds, 6,000 updates per run, 9 parallel CPU workers; movement cost is an explicit L1 proxy, not build/transport economics; replay-based verifier; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06rm_freeze.py`, `src/h06rm_runner.py`, `src/h06rm_archive_manifest.py`, `src/h06rm_verify.py`, config `configs/h06_replay_movecost_v1.json`, `experiments/h06_replay_movecost_v1/`, `reports/H06_REPLAY_MOVECOST_V1.md`.
