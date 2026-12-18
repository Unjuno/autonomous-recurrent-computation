# H06/R05/R12 six-task extension v1 (pass-count acquisition criterion primary)

Status: fixed before training. Date 2026-12-19. 18 new learning attempts (3 arms x 6 fresh seeds); prior ledger 3,143 -> 3,161. User-authorized no-fixed-cap phase.

## Scope

The five-task extension was the first formally supported multi-task result under the pass-count acquisition rule (both 2:1 arms all-five gates 6/6 seeds; combined .00039655/.00015987 vs .36375). This v1 extends to six tasks A->B->C->D->E->F and keeps the pass-count acquisition rule as primary, with per-seed TaskB/TaskD gate tables and factor correlations.

## Frozen model and protocol

- Fresh data seed 2026133400; model seeds 2026133401..3406.
- Six quadratic-basis tasks with fresh mixers; width28 or 56 torch core, horizon6, fixed readout pair h[12],h[13], task-channel input.
- Phase1 TaskA 2,000 updates; then B..F each 10 blocks x200 (12,000 updates total). Ratio 2:1 draws the oldest task twice then each other old task once, averaged.
- Arms (3x6=18): REPLAY_FIXED_W28 (reference), RATIO_2_1_W28, RATIO_2_1_W56.
- Records: final A-F val/test NMSE/pass/means, combined, all-six pass, per-seed B/D gate table, replay decisions, diagnostics, checkpoints, CPU.

## Frozen criteria and verdicts

- For each ratio arm vs REPLAY_FIXED_W28: `old_tasks_retained` iff A..E pass counts >= reference; `acquisition_preserved` iff TaskF pass count >= reference; `primary_improved` iff all-six pass count >= reference AND median combined < reference; `arm_supported` iff all three.
- `H06_FIVETASK_V1_SUPPORTED`-style overall: `H06_SIXTASK_V1_SUPPORTED` iff at least one arm supported; report ANY/NONE.
- Factor correlations (descriptive, n=18): TaskB pass vs combined; TaskD pass vs combined.
- No threshold changes after outcomes.

## Limits

Synthetic six-task quadratic proxy, width28/56, 3 arms x 6 seeds, 12,000 updates per run, 9 parallel CPU workers; parallel replay-based verifier; stored-data replay assumed free; factor analysis descriptive; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06g14_freeze.py`, `src/h06g14_runner.py`, `src/h06g14_archive_manifest.py`, `src/h06g14_verify.py`, config `configs/h06_sixtask_v1.json`, `experiments/h06_sixtask_v1/`, `reports/H06_SIXTASK_V1.md`.
