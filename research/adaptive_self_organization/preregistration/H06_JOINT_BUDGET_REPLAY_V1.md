# H06/R05/R12 joint-budget replay v1: 2:1 replay combined with balanced multi-task weighting

Status: fixed before training. Date: 2026-12-19. 24 new learning attempts (4 arms x 6 seeds); prior ledger 3,239 -> 3,263. User-authorized no-fixed-cap phase.

## Scope

The 2:1 replay schedule was supported on three-to-six-task retention, while the L1 movement-cost combination was negative. This v1 tests the joint-budget combination: weight the current task 0.5 and the old-task pool 0.5, with 2:1 weighting inside the old pool (TaskA doubled), and compare with plain 2:1, balanced joint training (each seen task once per update) and fixed replay.

## Frozen model and protocol

- Fresh data seed 2026134200; model seeds 2026134201..4206 (6 seeds).
- Three quadratic-basis tasks A->B->C at 2,000 updates each (10 blocks x200) after Phase1; width 28 torch core (readout pair h[12],h[13]); gate .01; lr .001; batch32; clip1; 9 parallel workers; per-seed gate table recorded.
- Update rules per phase p (old tasks T1..T_{p-1}):
  - REPLAY_FIXED: average of current plus one round-robin old draw.
  - RATIO_2_1: average of current plus old draws [T1,T1,T2] (p=3) or [T1,T1] (p=2).
  - JOINT_BALANCED: average of current plus one draw of each old task.
  - JOINT_PLUS_RATIO: 0.5*current + 0.5*mean(old draws [T1,T1,T2] or [T1,T1]).
- Arms (4x6=24).

## Frozen criteria and verdicts

- Summary per arm over6 seeds: A/B/C test pass counts, all-three pass count, medians A/B/C/combined test means, per-seed gate table, replay-on fraction, CPU.
- `joint_adds` iff median combined(JOINT_PLUS_RATIO) < median combined(RATIO_2_1) AND all-three pass count(JOINT_PLUS_RATIO) >= all-three pass count(RATIO_2_1).
- `H06_JOINT_BUDGET_REPLAY_V1_SUPPORTED` iff joint_adds; else `_NOT_SUPPORTED` (overall verdict). Descriptive comparisons vs REPLAY_FIXED and JOINT_BALANCED reported. No threshold changes after outcomes.

## Limits

Synthetic three-task quadratic proxy, width28, 4 arms x 6 seeds, 6,000 updates per run, 9 parallel CPU workers; replay-based verifier; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06jb_freeze.py`, `src/h06jb_runner.py`, `src/h06jb_archive_manifest.py`, `src/h06jb_verify.py`, config `configs/h06_joint_budget_replay_v1.json`, `experiments/h06_joint_budget_replay_v1/`, `reports/H06_JOINT_BUDGET_REPLAY_V1.md`.
