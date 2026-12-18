# H06/R05/R12 protect/acquire replay v2 with longer per-task budgets and an explicit A-replay floor on the three-task protocol — preregistration

Status: fixed before training. Date 2026-12-19 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**12** (4 arms ×3 fresh seeds); prior cumulative ledger2,975 -> **2,987**
(no fixed cap).

## Scope

v29 (three-task protect/acquire with a loss floor) was NOT_SUPPORTED: closed
loops improved TaskB and combined medians but lost TaskA, and TaskB was never
retained. A plausible cause is that with 2,000 updates per task the
intermediate task never reaches its gate, so the gate logic rarely sees a
"pass". This v2 doubles the per-task budget to 4,000 updates (20 blocks of
200) and adds an **explicit A-replay floor**: replay TaskA whenever TaskA's
validation mean exceeds the gate, regardless of the current task. Fresh
data/seeds; synthetic proxy only; no broad H06/R05/R12/H16/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026132500`; model seeds `2026132501..2503`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  Three quadratic-basis tasks with fresh mixers:
  TaskA `[[0.9,0.3,0.1],[-0.2,1.0,-0.25],[0.2,-0.15,0.95]]`,
  TaskB `[[1.0,-0.2,0.15],[0.25,0.9,0.3],[-0.1,0.2,1.05]]`,
  TaskC `[[0.85,0.2,-0.3],[-0.35,0.95,0.15],[0.15,-0.25,1.0]]`; targets `b@M`
  at active times `[1,3,5]`.
- Plain ARC-style torch core width14, horizon6, fixed readout, task-channel
  input, 196-param W (kernel metrics with c=0); Phase1 TaskA **4,000
  updates**; Phase2 TaskB **4,000** (20 blocks ×200); Phase3 TaskC **4,000**
  (20 blocks ×200) = 12,000 total. Block replay count 0/1 over old tasks
  round-robin. Adam lr0.001, batch32, clip1.0, gate .01, CPU single thread
  per run (9 parallel workers).
- Arms (4×3=12):
  - `REPLAY_FIXED` (reference): replay 1 every block.
  - `GATE_T001`: replay 1 iff the current task's validation mean <= .01.
  - `FLOOR_REPLAY`: protect flag (enter at <= .01, leave above .02), then
    replay 1.
  - `FLOOR_A_REPLAY`: replay 1 iff TaskA's validation mean > .01 (explicit
    A-protection floor), else 0.
- Records: final A/B/C val/test NMSE/pass/means, combined, all-three pass,
  first TaskB-gate block in Phase2 (censored=21), per-block replay decisions,
  diagnostics, checkpoints, CPU.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: A/B/C test pass counts, all-three pass count,
  medians A/B/C/combined test means, replay-on fraction, TaskB-gate reached
  count, cosAB, cosAC, effective rank, CPU.
- For each non-reference arm vs `REPLAY_FIXED`: `old_tasks_retained` iff
  median A and B < reference with pass counts >=; `acquisition_preserved` iff
  median C <= reference and C pass >=; `composite_improved` iff all-three
  pass count >= reference and median combined < reference; `arm_supported`
  iff all three. Verdicts `H06G5_{ARM}_SUPPORTED`/`_NOT_SUPPORTED`.
- `H06_PROTECT_ACQUIRE_REPLAY_V2_SUPPORTED` iff at least one arm
  (`GATE_T001`, `FLOOR_REPLAY`, `FLOOR_A_REPLAY`) is supported; report
  `H06_PA2_ANY_SUPPORTED`/`_NONE_SUPPORTED`. Descriptive: TaskB-gate reached
  count per arm. No threshold changes after outcomes.

## Limits

Synthetic shared-basis three-task quadratic proxy, plain torch core width14
horizon6 196-param W, Phase1 4,000 + 2×20 blocks×200 =12,000 updates, 4 arms×3
fresh seeds, 9 parallel CPU workers, probe-state MDP; gate/floor evaluated at
block starts only; verifier replays evaluation episodes and closed-loop block
decisions; stored-data replay assumed free; single-neuron ablation/boundary
and one-point gradient diagnostics only; no full circuit equivalence,
cumulative-capability proof, language/KV-cache/scaled architecture, biological
validation or economic movement cost; broad H06/R05/R12/H16/final-target
claim NOT_VERIFIED.

## Artifacts

`src/h06g5_freeze.py`, `src/h06g5_runner.py`,
`src/h06g5_archive_manifest.py`, `src/h06g5_verify.py`,
config `configs/h06_protect_acquire_replay_v2.json`,
`experiments/h06_protect_acquire_replay_v2/`,
`reports/H06_PROTECT_ACQUIRE_REPLAY_V2.md`.
