# H06/R05/R12 protect/acquire alternating replay with a loss floor on the three-task protocol v1 — preregistration

Status: fixed before training. Date 2026-12-19 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**12** (4 arms ×3 fresh seeds); prior cumulative ledger2,963 -> **2,975**
(no fixed cap).

## Scope

v27 (three-task gate replay) was NOT_SUPPORTED: gate arms improved TaskB and
combined medians but not TaskA, and TaskB was never retained. This v1 tests two
stronger closed-loop schedules: strict alternation of acquire (no replay) and
protect (replay 1) blocks, and a protect-with-floor controller (enter protect
when the current task's validation mean <= gate, leave protect if it rises
above 2*gate). Compared with fixed replay and the plain gate. Synthetic proxy
only; no broad H06/R05/R12/H16/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026132400`; model seeds `2026132401..2403`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  Three quadratic-basis tasks with fresh mixers:
  TaskA `[[1.0,-0.1,-0.2],[0.15,0.9,0.3],[0.2,-0.25,0.95]]`,
  TaskB `[[0.85,0.35,0.1],[-0.3,1.0,-0.2],[0.15,0.2,1.05]]`,
  TaskC `[[0.95,0.2,-0.3],[0.25,0.85,0.15],[-0.2,0.3,1.0]]`; targets `b@M` at
  active times `[1,3,5]`.
- Plain ARC-style torch core width14, horizon6, fixed readout, task-channel
  input, 196-param W (kernel metrics with c=0); Phase1 TaskA 2,000 updates;
  Phase2 TaskB 2,000 (10 blocks ×200); Phase3 TaskC 2,000 (10 blocks ×200).
  At each block of phases 2/3 the CURRENT task's validation mean decides the
  block replay count (0 or 1) over old tasks round-robin. Adam lr0.001,
  batch32, clip1.0, gate .01, CPU single thread per run (9 parallel workers).
- Arms (4×3=12):
  - `REPLAY_FIXED` (reference): replay 1 every block.
  - `GATE_T001`: replay 1 iff current validation mean <= .01.
  - `ALT_REPLAY`: replay 1 on odd blocks, 0 on even blocks.
  - `FLOOR_REPLAY`: a protect flag starts false; if not protecting, replay 0
    until current mean <= .01 which sets protect true; if protecting, replay 1
    until current mean > .02 which sets protect false.
- Records: final A/B/C val/test NMSE/pass/means, combined, all-three pass,
  per-block replay decisions, diagnostics, checkpoints, CPU.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: A/B/C test pass counts, all-three pass count,
  medians A/B/C/combined test means, replay-on fraction, cosAB, cosAC, w_l1
  mass, effective rank, CPU.
- For each non-reference arm vs `REPLAY_FIXED`: `old_tasks_retained` iff
  median A and B < reference with pass counts >=; `acquisition_preserved` iff
  median C <= reference and C pass >=; `composite_improved` iff all-three
  pass count >= reference and median combined < reference; `arm_supported`
  iff all three. Verdicts `H06G4_{ARM}_SUPPORTED`/`_NOT_SUPPORTED`.
- `H06_PROTECT_ACQUIRE_REPLAY_V1_SUPPORTED` iff at least one arm
  (`GATE_T001`, `ALT_REPLAY`, `FLOOR_REPLAY`) is supported; report
  `H06_PROTECT_ACQUIRE_ANY_SUPPORTED`/`_NONE_SUPPORTED`. No threshold changes
  after outcomes.

## Limits

Synthetic shared-basis three-task quadratic proxy, plain torch core width14
horizon6 196-param W, Phase1 2,000 + 2×10 blocks×200 =6,000 updates, 4 arms×3
fresh seeds, 9 parallel CPU workers, probe-state MDP; gate/floor evaluated at
block starts only; verifier replays evaluation episodes and closed-loop block
decisions; stored-data replay assumed free; single-neuron ablation/boundary
and one-point gradient diagnostics only; no full circuit equivalence,
cumulative-capability proof, language/KV-cache/scaled architecture, biological
validation or economic movement cost; broad H06/R05/R12/H16/final-target
claim NOT_VERIFIED.

## Artifacts

`src/h06g4_freeze.py`, `src/h06g4_runner.py`,
`src/h06g4_archive_manifest.py`, `src/h06g4_verify.py`,
config `configs/h06_protect_acquire_replay_v1.json`,
`experiments/h06_protect_acquire_replay_v1/`,
`reports/H06_PROTECT_ACQUIRE_REPLAY_V1.md`.
