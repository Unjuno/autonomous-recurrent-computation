# H06/R05/R12 protect/acquire replay v3: wider core for a learnable intermediate task and per-task replay ratios on the three-task protocol — preregistration

Status: fixed before training. Date 2026-12-19 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**12** (4 arms ×3 fresh seeds); prior cumulative ledger2,987 -> **2,999**
(no fixed cap).

## Scope

In v29/v31 the intermediate TaskB never reached its gate even at 4,000
updates, so schedule comparisons were dominated by an unlearnable task. This
v3 widens the core (width 28 instead of 14, same fixed readout pair) to give
the intermediate task a chance, and adds a **per-task replay ratio vector**
arm (TaskA doubled) alongside fixed replay, gate-triggered replay and the
protect-with-floor controller. Fresh data/seeds; synthetic proxy only; no
broad H06/R05/R12/H16/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026132600`; model seeds `2026132601..2603`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  Three quadratic-basis tasks with fresh mixers:
  TaskA `[[0.95,-0.3,0.1],[0.2,0.9,-0.2],[-0.15,0.25,1.0]]`,
  TaskB `[[0.9,0.2,-0.25],[-0.3,1.0,0.15],[0.2,-0.1,0.95]]`,
  TaskC `[[1.0,0.1,-0.2],[0.25,0.85,0.3],[-0.2,0.15,0.9]]`; targets `b@M` at
  active times `[1,3,5]`.
- Plain ARC-style torch core **width 28**, horizon6, fixed readout pair
  h[12],h[13], task-channel input; Phase1 TaskA 2,000 updates; Phase2 TaskB
  2,000 (10 blocks ×200); Phase3 TaskC 2,000 (10 blocks ×200). Replay draws
  over old tasks round-robin and averages gradients. Adam lr0.001, batch32,
  clip1.0, gate .01, CPU single thread per run (9 parallel workers).
- Arms (4×3=12):
  - `REPLAY_FIXED` (reference): r=1 every block of phases 2/3.
  - `GATE_T001`: r=1 iff the current task's validation mean <= .01.
  - `FLOOR_REPLAY`: protect flag (enter at <= .01, leave above .02), r=1 when
    protecting.
  - `PER_TASK_RATIO`: r=2 in Phase2 (A twice), r=3 in Phase3 with round-robin
    order A,B,A (TaskA doubled relative to TaskB).
- Records: final A/B/C val/test NMSE/pass/means, combined, all-three pass,
  first TaskB-gate block, per-block replay decisions, diagnostics,
  checkpoints, CPU.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: A/B/C test pass counts, all-three pass count,
  medians A/B/C/combined test means, replay-on fraction, cosAB, cosAC,
  effective rank, CPU.
- For each non-reference arm vs `REPLAY_FIXED`: `old_tasks_retained` iff
  median A and B < reference with pass counts >=; `acquisition_preserved` iff
  median C <= reference and C pass >=; `composite_improved` iff all-three
  pass count >= reference and median combined < reference; `arm_supported`
  iff all three. Verdicts `H06G6_{ARM}_SUPPORTED`/`_NOT_SUPPORTED`.
- `H06_PA_PERTASK_V3_SUPPORTED` iff at least one arm (`GATE_T001`,
  `FLOOR_REPLAY`, `PER_TASK_RATIO`) is supported; report
  `H06_PA3_ANY_SUPPORTED`/`_NONE_SUPPORTED`. Descriptive: TaskB-gate reached
  count per arm. No threshold changes after outcomes.

## Limits

Synthetic shared-basis three-task quadratic proxy, plain torch core width 28
horizon6, Phase1 2,000 + 2×10 blocks×200 =6,000 updates, 4 arms×3 fresh seeds,
9 parallel CPU workers, probe-state MDP; gate/floor evaluated at block starts
only; verifier replays evaluation episodes and closed-loop block decisions;
stored-data replay assumed free; single-neuron ablation/boundary and one-point
gradient diagnostics only; no full circuit equivalence, cumulative-capability
proof, language/KV-cache/scaled architecture, biological validation or
economic movement cost; broad H06/R05/R12/H16/final-target claim
NOT_VERIFIED.

## Artifacts

`src/h06g6_freeze.py`, `src/h06g6_runner.py`,
`src/h06g6_archive_manifest.py`, `src/h06g6_verify.py`,
config `configs/h06_pa_pertask_v3.json`,
`experiments/h06_pa_pertask_v3/`,
`reports/H06_PA_PERTASK_V3.md`.
