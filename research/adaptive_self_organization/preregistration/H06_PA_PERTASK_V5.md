# H06/R05/R12 per-task replay ratio v5: pass-count acquisition criterion, correctly applied per-arm width, six seeds, multivariate diagnostics — preregistration

Status: fixed before training. Date 2026-12-19 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**24** (4 arms ×6 fresh seeds); prior cumulative ledger3,029 -> **3,053**
(no fixed cap).

## Scope

v33 (v4) had three documented issues: the frozen code applied the v32 median
acquisition rule while the prereg specified TaskC pass count ≥ reference; the
width-56 arm was never applied (arm_width ignored); and only 3 seeds per arm
in the earlier rounds. This v5 fixes the acquisition criterion to the
**pass-count rule**, actually applies **per-arm width**, uses **six fresh
seeds**, and adds a small multivariate analysis over final diagnostics. It
compares fixed replay, ratio 2:1 at width 28 and 56, and equal-joint
training. Synthetic proxy only; no broad H06/R05/R12/H16/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026132800`; model seeds `2026132801..2806` (6 seeds).
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  Three quadratic-basis tasks with fresh mixers:
  TaskA `[[1.0,-0.25,0.2],[0.15,0.9,-0.3],[-0.2,0.1,0.95]]`,
  TaskB `[[0.85,0.3,0.15],[-0.2,1.0,-0.25],[0.25,-0.15,0.9]]`,
  TaskC `[[0.9,-0.1,0.35],[0.3,0.85,-0.2],[-0.25,0.2,1.0]]`; targets `b@M` at
  active times `[1,3,5]`.
- Torch core with **per-arm width** (28 or 56), horizon6, fixed readout pair
  h[12],h[13], task-channel input; Phase1 TaskA 2,000 updates; Phase2 TaskB
  2,000 (10 blocks ×200); Phase3 TaskC 2,000 (10 blocks ×200). Adam lr0.001,
  batch32, clip1.0, gate .01, CPU single thread per run (9 parallel workers).
- Arms (4×6=24):
  - `REPLAY_FIXED_W28` (reference): width28, r=1 round-robin every block.
  - `RATIO_2_1_W28`: width28, phase2 A×2; phase3 A×2 then B×1, averaged.
  - `RATIO_2_1_W56`: same at width56 (actually applied).
  - `JOINT_BALANCED_W28`: one draw per old task each update.
- Records: final A/B/C val/test NMSE/pass/means, combined, all-three pass,
  width, per-block replay decisions, diagnostics (cosAB, cosAC, w_l1_mass,
  effective rank), checkpoints, CPU.

## Frozen criteria and verdicts

- Summary per arm over6 seeds: A/B/C test pass counts, all-three pass count,
  medians A/B/C/combined test means, replay-on fraction, cosAB, cosAC, w_l1
  mass, effective rank, CPU.
- For each non-reference arm vs `REPLAY_FIXED_W28`:
  `old_tasks_retained` iff A pass ≥ reference AND B pass ≥ reference AND
  median A < reference AND median B < reference;
  `acquisition_preserved` iff **TaskC pass count ≥ reference** (pass-count
  rule, as preregistered here and in v4);
  `primary_improved` iff all-three pass count ≥ reference AND median combined
  < reference; `arm_supported` iff all three. Verdicts
  `H06G8_{ARM}_SUPPORTED`/`_NOT_SUPPORTED`.
- `H06_PA_PERTASK_V5_SUPPORTED` iff at least one arm is supported; report
  `H06_PA5_ANY_SUPPORTED`/`_NONE_SUPPORTED`.
- Multivariate diagnostics (zero-learning component of this study): features
  [cos_AB, cos_AC, w_l1_mass, effective_rank_w, replay_on_fraction] over all
  24 runs, z-scored, ridge lambda1.0, leave-one-out CV predicting combined
  error; `H06_MV_DIAGNOSTICS_SUPPORTED_EXPLORATORY` iff LOO Spearman ≥ .7 AND
  LOO R² > 0. No threshold changes after outcomes.

## Limits

Synthetic shared-basis three-task quadratic proxy, plain torch core width28/56
horizon6, Phase1 2,000 + 2×10 blocks×200 =6,000 updates, 4 arms×6 fresh seeds,
9 parallel CPU workers, probe-state MDP; gate evaluated at block starts only;
verifier replays evaluation episodes and closed-loop block decisions;
stored-data replay assumed free; multivariate analysis n=24 with 5 features is
exploratory; no full circuit equivalence, cumulative-capability proof,
language/KV-cache/scaled architecture, biological validation or economic
movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06g8_freeze.py`, `src/h06g8_runner.py`,
`src/h06g8_archive_manifest.py`, `src/h06g8_verify.py`,
config `configs/h06_pa_pertask_v5.json`,
`experiments/h06_pa_pertask_v5/`,
`reports/H06_PA_PERTASK_V5.md`.
