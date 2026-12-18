# H06/R05/R12 five-task extension v1 with the pass-count acquisition criterion

Status: fixed before training. Date 2026-12-19 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**18** (3 arms ×6 fresh seeds); prior cumulative ledger3,125 -> **3,143**
(no fixed cap).

## Scope

The three- and four-task extensions kept every task at gate on every seed for
the 2:1 replay schedule but the median-based acquisition rule marked them
NOT_SUPPORTED. This v1 extends to **five tasks** A→B→C→D→E and preregisters
the **pass-count acquisition rule** (`TaskE pass count >= reference`) plus an
**all-five-gates primary criterion**, with per-seed TaskB/TaskD gate tables and
a descriptive correlation between intermediate-task passes and final
combined error. Synthetic proxy only; no broad H06/R05/R12/H16/final-target
claim.

## Frozen model and protocol

- Fresh data seed `2026133300`; model seeds `2026133301..3306` (6 seeds).
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  Five quadratic-basis tasks with fresh mixers:
  TaskA `[[0.95,-0.2,0.1],[0.2,0.9,-0.25],[-0.15,0.3,1.0]]`,
  TaskB `[[0.9,0.25,-0.2],[-0.3,1.0,0.15],[0.2,-0.1,0.95]]`,
  TaskC `[[1.0,-0.1,0.3],[0.25,0.85,-0.2],[-0.2,0.15,0.9]]`,
  TaskD `[[0.85,0.3,0.15],[-0.2,0.95,0.25],[0.1,-0.25,1.05]]`,
  TaskE `[[0.95,0.15,-0.25],[0.3,0.9,0.2],[-0.1,-0.2,0.85]]`; targets `b@M` at
  active times `[1,3,5]`.
- Torch core width28 or 56, horizon6, fixed readout pair h[12],h[13],
  task-channel input; Phase1 TaskA 2,000 updates; then B, C, D, E each
  10 blocks ×200 (10,000 updates total). Replay draws per update over old
  tasks with ratio A:B = 2:1: draw the oldest task twice, then each other old
  task once (phase2 A,A; phase3 A,A,B; phase4 A,A,B,C; phase5 A,A,B,C,D),
  gradient averaged over 1+r draws. Adam lr0.001, batch32, clip1.0, gate .01,
  CPU single thread per run (9 parallel workers).
- Arms (3×6=18): `REPLAY_FIXED_W28` (reference), `RATIO_2_1_W28`,
  `RATIO_2_1_W56`.
- Records: final A–E val/test NMSE/pass/means, combined, all-five pass,
  per-seed B and D gate table, per-block replay decisions, diagnostics,
  checkpoints, CPU.

## Frozen criteria and verdicts

- Summary per arm over6 seeds: A–E test pass counts, all-five pass count, medians A–E/combined test means, per-seed B/D table, replay-on fraction, cosAB, cosAC, CPU.
- For each ratio arm vs `REPLAY_FIXED_W28`:
  `old_tasks_retained` iff A,B,C,D pass counts ≥ reference;
  `acquisition_preserved` iff TaskE pass count ≥ reference;
  `primary_improved` iff all-five pass count ≥ reference AND median combined
  < reference; `arm_supported` iff all three. Verdicts
  `H06G13_{ARM}_SUPPORTED`/`_NOT_SUPPORTED`.
- `H06_FIVETASK_V1_SUPPORTED` iff at least one arm supported; report
  `H06_PA13_ANY_SUPPORTED`/`_NONE_SUPPORTED`.
- Descriptive factor analysis: Spearman across the 18 runs between TaskB test pass
  (binary) and final combined error, and between TaskD pass and combined.
- No threshold changes after outcomes.

## Limits

Synthetic five-task quadratic proxy, width28/56, 6 arms? no: 3 arms×6 seeds,
10,000 updates per run, 9 parallel CPU workers; replay-based verifier
(imports the frozen implementation); stored-data replay assumed free; factor
analysis n=18 descriptive only; no full circuit equivalence,
cumulative-capability proof, language/KV-cache/scaled architecture, biological
validation or economic movement cost; broad H06/R05/R12/H16/final-target
claim NOT_VERIFIED.

## Artifacts

`src/h06g13_freeze.py`, `src/h06g13_runner.py`,
`src/h06g13_archive_manifest.py`, `src/h06g13_verify.py`,
config `configs/h06_fivetask_v1.json`,
`experiments/h06_fivetask_v1/`,
`reports/H06_FIVETASK_V1.md`.
