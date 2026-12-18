# H06/R05/R12 per-task replay ratio v4: pass-count acquisition criterion, ratio vectors {1:0, 2:1, 4:1}, width 28 vs 56, five seeds, joint-balanced combination — preregistration

Status: fixed before training. Date 2026-12-19 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**30** (6 arms ×5 fresh seeds); prior cumulative ledger2,999 -> **3,029**
(no fixed cap).

## Scope

v32 found the first all-three-gates solution (PER_TASK_RATIO, A:B=2:1, width
28, all gates on all 3 seeds, combined .00061002 vs .35194) but the frozen
TaskC-median acquisition rule left it NOT_SUPPORTED (C median .00064554 vs
.00052979 with C passing 3/3 in both). This v4 preregisters a **pass-count
acquisition criterion** (`TaskC pass count >= reference`) and an
**all-three-pass primary criterion**, sweeps ratio vectors {1:0, 2:1, 4:1},
compares width 28 vs 56 for 2:1, adds a balanced joint multi-task arm, and
uses **five fresh seeds**. Synthetic proxy only; no broad H06/R05/R12/H16/
final-target claim.

## Frozen model and protocol

- Fresh data seed `2026132700`; model seeds `2026132701..2705` (5 seeds).
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  Three quadratic-basis tasks with fresh mixers:
  TaskA `[[0.9,-0.2,0.3],[0.25,1.0,-0.15],[-0.1,0.2,0.95]]`,
  TaskB `[[1.0,0.15,-0.25],[-0.2,0.9,0.35],[0.2,-0.1,0.85]]`,
  TaskC `[[0.95,0.3,0.1],[-0.25,0.85,-0.3],[0.15,0.25,1.0]]`; targets `b@M` at
  active times `[1,3,5]`.
- Torch core width from the arm (28 or 56), horizon6, fixed readout pair
  h[12],h[13], task-channel input; Phase1 TaskA 2,000 updates; Phase2 TaskB
  2,000 (10 blocks ×200); Phase3 TaskC 2,000 (10 blocks ×200). Adam lr0.001,
  batch32, clip1.0, gate .01, CPU single thread per run (9 parallel workers).
- Replay draws per update in phases 2/3 over old tasks with the arm's ratio
  vector (A:B): phase2 draws A `a` times; phase3 draws A `a` times then B `b`
  times (order fixed A's then B's), gradient averaged over 1+r draws.
- Arms (6×5=30):
  - `REPLAY_FIXED_W28` (reference): width28, r=1 round-robin every block.
  - `RATIO_2_1_W28`: a=2,b=1.
  - `RATIO_4_1_W28`: a=4,b=1.
  - `RATIO_1_0_W28`: a=1,b=0.
  - `RATIO_2_1_W56`: a=2,b=1 at width56.
  - `JOINT_BALANCED_W28`: r=phase-1 with one draw of each old task (equal joint
    over all seen tasks each update).
- Records: final A/B/C val/test NMSE/pass/means, combined, all-three pass,
  width, per-block replay decisions, diagnostics, checkpoints, CPU.

## Frozen criteria and verdicts

- Summary per arm over5 seeds: A/B/C test pass counts, all-three pass count, medians A/B/C/combined test means, replay-on fraction, cosAB, cosAC, effective rank, CPU.
- For each non-reference arm vs `REPLAY_FIXED_W28`:
  `old_tasks_retained` iff A pass count >= reference AND B pass count >=
  reference AND median A < reference AND median B < reference;
  `acquisition_preserved` iff TaskC pass count >= reference (pass-count
  criterion, preregistered change from the median rule of v32);
  `primary_improved` iff all-three pass count >= reference AND median
  combined < reference; `arm_supported` iff all three. Verdicts
  `H06G7_{ARM}_SUPPORTED`/`_NOT_SUPPORTED`.
- `H06_PA_PERTASK_V4_SUPPORTED` iff at least one arm is supported; report
  `H06_PA4_ANY_SUPPORTED`/`_NONE_SUPPORTED`. No threshold changes after
  outcomes.

## Limits

Synthetic shared-basis three-task quadratic proxy, plain torch core width28/56
horizon6, Phase1 2,000 + 2×10 blocks×200 =6,000 updates, 6 arms×5 fresh
seeds, 9 parallel CPU workers, probe-state MDP; gate evaluated at block starts
only; verifier replays evaluation episodes and closed-loop block decisions;
stored-data replay assumed free; no full circuit equivalence,
cumulative-capability proof, language/KV-cache/scaled architecture, biological
validation or economic movement cost; broad H06/R05/R12/H16/final-target
claim NOT_VERIFIED.

## Artifacts

`src/h06g7_freeze.py`, `src/h06g7_runner.py`,
`src/h06g7_archive_manifest.py`, `src/h06g7_verify.py`,
config `configs/h06_pa_pertask_v4.json`,
`experiments/h06_pa_pertask_v4/`,
`reports/H06_PA_PERTASK_V4.md`.
