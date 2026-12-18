# H06/R05/R12 gate-triggered replay v2 on the three-task retention protocol: trigger threshold and hysteresis variants — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**12** (4 arms ×3 fresh seeds); prior cumulative ledger2,935 -> **2,947**
(no fixed cap).

## Scope

v26 showed on two tasks that deferring replay until the new task's validation
gate is reached (then replaying at ratio 1) beats fixed replay on the frozen
criteria, while heavier post-gate replay over-corrects. This v2 extends the
mechanism to the **three-task retention protocol A→B→C** and compares trigger
variants: strict gate .01, looser .02, and a hysteresis (latched) trigger.
Synthetic proxy only; no broad H06/R05/R12/H16/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026132200`; model seeds `2026132201..2203`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  Three quadratic-basis tasks with fresh mixers:
  TaskA `[[0.95,-0.2,0.15],[0.2,1.0,-0.3],[-0.1,0.25,0.9]]`,
  TaskB `[[0.9,0.3,-0.15],[-0.25,0.95,0.2],[0.15,-0.2,1.05]]`,
  TaskC `[[1.0,0.1,-0.25],[-0.3,0.9,0.35],[0.2,-0.15,0.95]]`; targets `b@M` at
  active times `[1,3,5]`.
- Plain ARC-style torch core width14, horizon6, fixed readout, task-channel
  input, 308-param (W,c); Phase1 TaskA 2,000 updates; Phase2 TaskB 2,000
  updates (10 blocks ×200); Phase3 TaskC 2,000 updates (10 blocks ×200).
  At each block in phases 2/3 the CURRENT task's validation mean decides that
  block's replay count: 0 or 1. Replay draws one minibatch round-robin over
  the old tasks (A in phase2; A,B in phase3) and averages its gradient with
  the current task gradient. Adam lr0.001, batch32, clip1.0, gate all3
  outputs NMSE≤0.01 per task, CPU single thread per run (9 parallel workers).
- Arms (4×3=12):
  - `REPLAY_FIXED` (reference): replay 1 every block of phases 2/3.
  - `GATE_T001`: replay 1 iff current validation mean ≤ .01.
  - `GATE_T002`: replay 1 iff current validation mean ≤ .02.
  - `GATE_HYST`: replay 1 iff current validation mean ≤ .01, latched once
    triggered within each phase.
- Records: final A/B/C val/test NMSE/pass/means, combined test mean, all-three
  pass, per-block replay decisions, diagnostics (cosAB, overlap, effective
  neurons/paths, w_l1_mass, rank), checkpoints, CPU.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: A/B/C test pass counts, all-three pass count,
  medians A/B/C/combined test means, replay-on fraction, cosAB, overlap,
  effective neurons/paths, CPU.
- For each gate arm vs `REPLAY_FIXED`: `old_tasks_retained` iff median A and
  B < reference with pass counts ≥; `acquisition_preserved` iff median C ≤
  reference and C pass≥; `composite_improved` iff all-three pass count ≥
  reference and median combined < reference; `arm_supported` iff all three.
  Verdicts `H06G3_{ARM}_SUPPORTED`/`_NOT_SUPPORTED`.
- `H06_GATE_TRIGGERED_REPLAY_V2_SUPPORTED` iff at least one gate arm is
  supported; report `H06_GATE2_ANY_SUPPORTED`/`_NONE_SUPPORTED`. No threshold
  changes after outcomes.

## Limits

Synthetic shared-basis three-task quadratic proxy, plain torch core width14
horizon6 308 params, Phase1 2,000 + 2×10 blocks×200 =6,000 updates, 4 arms×3
fresh seeds, 9 parallel CPU workers, probe-state MDP; gate evaluated at block
starts only; verifier replays evaluation episodes and closed-loop block
decisions; stored-data replay assumed free; single-neuron ablation/boundary
and one-point gradient diagnostics only; no full circuit equivalence,
cumulative-capability proof, language/KV-cache/scaled architecture, biological
validation or economic movement cost; broad H06/R05/R12/H16/final-target
claim NOT_VERIFIED.

## Artifacts

`src/h06g3_freeze.py`, `src/h06g3_runner.py`,
`src/h06g3_archive_manifest.py`, `src/h06g3_verify.py`,
config `configs/h06_gate_triggered_replay_v2.json`,
`experiments/h06_gate_triggered_replay_v2/`,
`reports/H06_GATE_TRIGGERED_REPLAY_V2.md`.
