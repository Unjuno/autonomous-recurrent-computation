# H16/R18 synchronization mechanism v23: readout injection on the three-task retention protocol with readout-side controls at matched capacity — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**15** (5 arms ×3 fresh seeds); prior cumulative ledger2,872 -> **2,887**
(no fixed cap).

## Scope

v22 showed on a two-task protocol that the readout-pair injection gain is not
specific (readout-side phase-broken and fixed `P_inj` controls also met the
criteria). This v23 asks whether the readout injection picture changes on the
**three-task retention protocol** A→B→C, where old tasks must be retained after
two further acquisitions: `READOUT_R4` vs `BASELINE` with readout-side
`READOUT_R4_BROKEN` and `READOUT_R4_FIXED` controls at the same 130 active
parameters plus `STATE_R4` for location context. Fresh data/seeds; synthetic
proxy only; no broad H16/R18/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026131800`; model seeds `2026131801..1803`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  Three tasks from the shared quadratic basis `b=[.5u²,.5v²,.5uv]` with fresh
  mixers: TaskA `[[0.95,-0.1,0.2],[0.15,1.0,-0.25],[-0.2,0.3,0.9]]`,
  TaskB `[[0.9,0.35,-0.1],[-0.3,0.85,0.3],[0.2,-0.2,1.05]]`,
  TaskC `[[1.0,0.15,-0.3],[0.25,0.9,0.2],[-0.15,0.35,0.95]]`; targets `b@M` at
  active times `[1,3,5]`.
- Torch core width14, horizon6, fixed readout, task-channel input; sequential
  training A→B→C with **2,000 updates per task** (6,000 total); modules active
  from Phase2 on and at evaluation. Adam lr0.001, batch32, clip1.0, gate
  all3 outputs NMSE≤0.01 per task, CPU single thread per run (6 parallel
  workers).
- Arms (5×3=15): `BASELINE`; `READOUT_R4`; `READOUT_R4_BROKEN`;
  `READOUT_R4_FIXED`; `STATE_R4`. All module arms use rank4 (`n_phase4`, 130
  total sync parameters). `ARM_SPEC` mapping plus construction asserts on
  n_phase, phase mode, injection location and `P_inj.requires_grad`.
- Records: final A/B/C val/test NMSE/pass/means, combined test mean, all-three
  pass, params, sync params, injection location, phase diagnostics, ablation
  overlap/Jaccard, effective neurons/paths, w_l1_mass, rank, checkpoint, CPU.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: A/B/C val/test pass counts, all-three pass
  count (max3), medians A/B/C/combined test means, overlap, Jaccard,
  effective neurons/paths, phase order/target error, params, CPU.
- For each module arm vs `BASELINE`: `old_tasks_retained` iff median A <
  BASELINE A AND median B < BASELINE B AND A pass≥ AND B pass≥;
  `acquisition_preserved` iff median C ≤ BASELINE C AND C pass≥;
  `composite_improved` iff all-three pass count ≥ BASELINE AND median combined
  < BASELINE; `arm_supported` iff all three. Per-arm verdicts
  `H16V23_{ARM}_SUPPORTED`/`_NOT_SUPPORTED`.
- `readout_specific` iff `READOUT_R4` supported AND `READOUT_R4_BROKEN` and
  `READOUT_R4_FIXED` both NOT supported → `H16_READOUT_SPECIFIC`; else
  `H16_READOUT_NOT_SPECIFIC`.
- `H16_READOUT_INJECTION_V1_SUPPORTED` iff readout_specific; else
  `_NOT_SUPPORTED`. `STATE_R4` compared descriptively. No threshold changes
  after outcomes.

## Limits

Synthetic shared-basis three-task quadratic proxy, torch core width14
horizon6, readout-pair injection masks to h[12],h[13], rank4 (130 active)
with phase-broken and fixed-`P_inj` readout controls plus full-state injection,
5 arms×3 fresh seeds, 6,000 sequential updates (2,000 per task), 6 parallel
CPU workers; single-neuron ablation, boundary knockout and phase order/
coupling proxies only; verifier replays full training trajectories; no
spectral proof, full circuit equivalence, biological validation or economic
movement cost; broad H16/R18/final-target claim NOT_VERIFIED.

## Artifacts

`src/h16v23_freeze.py`, `src/h16v23_runner.py`,
`src/h16v23_archive_manifest.py`, `src/h16v23_verify.py`,
config `configs/h16_sync_coupled_v23.json`,
`experiments/h16_sync_coupled_v23/`,
`reports/H16_SYNC_COUPLED_V23.md`.
