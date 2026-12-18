# H06/R05/R12 width capacity-vs-representation test v7: restricted-active W56 vs W28 vs W56 at ratio 2:1

Status: fixed before training. Date 2026-12-19 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**18** (3 arms ×6 fresh seeds); prior cumulative ledger3,089 -> **3,107**
(no fixed cap).

## Scope

v6 found width56 clearly better than width28 at ratio 2:1 (combined
.00047033 vs .00077876), but width56 also has ~4× the parameters, so the
effect could be capacity or representation. This v7 separates them: a
`W56_SUBSET28` arm keeps the full width-56 state but makes only the leading
28×28 W block and 28 c rows learnable (gradients masked; the remaining
weights stay at their deterministic init). Its **active** parameter count
equals W28's exactly (28²+28·8 = 1,008), while its total width and frozen
state match W56. If restricted W56 behaves like W28, the width gain is
capacity; if it behaves like W56, the wider representation itself matters.
Synthetic proxy only; no broad H06/R05/R12/H16/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026133000`; model seeds `2026133001..3006` (6 seeds).
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  Three quadratic-basis tasks with fresh mixers:
  TaskA `[[0.9,0.2,-0.15],[-0.3,0.95,0.25],[0.1,-0.2,1.0]]`,
  TaskB `[[1.0,-0.2,0.3],[0.15,0.85,-0.25],[-0.2,0.3,0.9]]`,
  TaskC `[[0.85,0.3,0.1],[-0.2,1.0,0.2],[0.25,-0.15,0.95]]`; targets `b@M` at
  active times `[1,3,5]`.
- Torch core width28 or 56, horizon6, fixed readout pair h[12],h[13],
  task-channel input; three tasks A→B→C at 2,000 updates each (10 blocks
  ×200); ratio 2:1 draws A×2 (Phase2) and A×2,B×1 (Phase3), averaged. Adam
  lr0.001, batch32, clip1.0, gate .01, CPU single thread per run
  (9 parallel workers). `W56_SUBSET28` masks W-gradient rows/columns ≥28 and
  c-gradient rows ≥28 to zero every update (frozen entries keep their
  deterministic init; Adam moments stay zero there).
- Arms (3×6=18):
  - `RATIO_2_1_W28` (reference).
  - `RATIO_2_1_W56`.
  - `RATIO_2_1_W56_SUBSET28`.
- Records: final A/B/C val/test NMSE/pass/means, combined, all-three pass,
  width, per-block replay decisions, per-seed TaskB pass, diagnostics,
  checkpoints, CPU.

## Frozen criteria and verdicts

- Summary per arm over6 seeds: A/B/C test pass counts, all-three pass count, medians A/B/C/combined test means, per-seed TaskB table, replay-on fraction, cosAB, cosAC, w_l1 mass, effective rank, CPU.
- `w56_better` iff combined(W56) < combined(W28).
- `capacity_effect` iff combined(W56) < combined(W56_SUBSET28).
- `representation_effect` iff combined(W56_SUBSET28) < combined(W28).
- `H06_WIDTH_EFFECT_V1_SUPPORTED` iff representation_effect; else
  `_NOT_SUPPORTED`. Report `H06_WIDTH_CAPACITY_EFFECT`/`_NO_CAPACITY_EFFECT`
  and `H06_WIDTH_REPRESENTATION_EFFECT`/`_NO_REPRESENTATION_EFFECT`.
  Per-seed TaskB factor analysis: descriptive Spearman across the 18 runs
  between final TaskA error and TaskB pass (binary). No threshold changes
  after outcomes.

## Limits

Synthetic shared-basis three-task quadratic proxy, torch core width28/56
horizon6, 3 arms×6 fresh seeds, 6,000 updates per run, 9 parallel CPU workers,
probe-state MDP; gate evaluated at block starts only; verifier replays
evaluation episodes and closed-loop block decisions; the subset arm tests a
28-dim learned subspace inside a 56-dim state, which is one operationalization
of representation; stored-data replay assumed free; no full circuit
equivalence, cumulative-capability proof, language/KV-cache/scaled
architecture, biological validation or economic movement cost; broad
H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06g10_freeze.py`, `src/h06g10_runner.py`,
`src/h06g10_archive_manifest.py`, `src/h06g10_verify.py`,
config `configs/h06_width_capacity_v7.json`,
`experiments/h06_width_capacity_v7/`,
`reports/H06_WIDTH_CAPACITY_V7.md`.
