# H06/R05/R12 per-task replay ratio v6: symmetric ratio grid at two widths with per-seed TaskB analysis and a descriptive width-effect test

Status: fixed before training. Date 2026-12-19 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**36** (6 arms ×6 fresh seeds); prior cumulative ledger3,053 -> **3,089**
(no fixed cap).

## Scope

v5 supported only the 2:1 ratio at widths 28 and 56 on six seeds and one task
family. This v6 preregisters the **symmetric ratio grid** A:B = {1:0, 1:1,
2:1, 4:1} at width28 plus 2:1 at width56, with the pass-count acquisition rule
and per-arm width applied, six fresh seeds, a per-seed TaskB gate table, and a
descriptive width-effect test (is the width56 gain consistent with extra
capacity?). Synthetic proxy only; no broad H06/R05/R12/H16/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026132900`; model seeds `2026132901..2906` (6 seeds).
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  Three quadratic-basis tasks with fresh mixers:
  TaskA `[[0.95,-0.15,0.25],[-0.25,0.9,0.2],[0.15,-0.3,1.0]]`,
  TaskB `[[0.9,0.3,-0.2],[0.2,1.0,-0.15],[-0.25,0.1,0.9]]`,
  TaskC `[[1.0,-0.2,0.15],[0.3,0.85,0.25],[-0.1,0.2,0.95]]`; targets `b@M` at
  active times `[1,3,5]`.
- Torch core with per-arm width (28 or 56), horizon6, fixed readout pair
  h[12],h[13], task-channel input; Phase1 TaskA 2,000 updates; Phase2 TaskB
  2,000 (10 blocks ×200); Phase3 TaskC 2,000 (10 blocks ×200). Adam lr0.001,
  batch32, clip1.0, gate .01, CPU single thread per run (9 parallel workers).
- Arms (6×6=36):
  - `REPLAY_FIXED_W28` (reference): width28, r=1 round-robin.
  - `RATIO_1_0_W28`: phase2 A×1; phase3 A×1 (B none).
  - `RATIO_1_1_W28`: phase2 A×1; phase3 A×1 then B×1.
  - `RATIO_2_1_W28`: phase2 A×2; phase3 A×2 then B×1.
  - `RATIO_4_1_W28`: phase2 A×4; phase3 A×4 then B×1.
  - `RATIO_2_1_W56`: as 2:1 at width56.
- Records: final A/B/C val/test NMSE/pass/means, combined, all-three pass,
  width, per-block replay decisions, diagnostics, checkpoints, CPU.

## Frozen criteria and verdicts

- Summary per arm over6 seeds: A/B/C test pass counts, all-three pass count, medians A/B/C/combined test means, per-seed TaskB gate table, replay-on fraction, cosAB, cosAC, w_l1 mass, effective rank, CPU.
- For each non-reference arm vs `REPLAY_FIXED_W28`: `old_tasks_retained` iff A and B pass ≥ reference and both medians < reference; `acquisition_preserved` iff TaskC pass count ≥ reference; `primary_improved` iff all-three pass count ≥ reference and combined median < reference; `arm_supported` iff all three. Verdicts `H06G9_{ARM}_SUPPORTED`/`_NOT_SUPPORTED`.
- `H06_PA_PERTASK_V6_SUPPORTED` iff at least one arm supported; report `H06_PA6_ANY_SUPPORTED`/`_NONE_SUPPORTED` and `best_ratio_arm` (lowest combined median among supported arms).
- Width effect (descriptive): `width_benefit` iff RATIO_2_1_W56 combined < RATIO_2_1_W28 combined; since W56 also has ~4× the parameters, a positive result is stated to be consistent with a capacity effect and not a representation-specific test; `H16...`-style causality is not claimed.
- No threshold changes after outcomes.

## Limits

Synthetic shared-basis three-task quadratic proxy, plain torch core width28/56
horizon6, Phase1 2,000 + 2×10 blocks×200 =6,000 updates, 6 arms×6 fresh seeds,
9 parallel CPU workers, probe-state MDP; gate evaluated at block starts only;
verifier replays evaluation episodes and closed-loop block decisions;
stored-data replay assumed free; width effect confounds capacity with
representation; no full circuit equivalence, cumulative-capability proof,
language/KV-cache/scaled architecture, biological validation or economic
movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06g9_freeze.py`, `src/h06g9_runner.py`,
`src/h06g9_archive_manifest.py`, `src/h06g9_verify.py`,
config `configs/h06_pa_pertask_v6.json`,
`experiments/h06_pa_pertask_v6/`,
`reports/H06_PA_PERTASK_V6.md`.
