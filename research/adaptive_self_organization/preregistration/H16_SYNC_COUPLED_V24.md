# H16/R18 synchronization mechanism v24: three-task state injection with state-side controls and scalar-readout injection — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**15** (5 arms ×3 fresh seeds); prior cumulative ledger2,887 -> **2,902**
(no fixed cap).

## Scope

v23 found on the three-task A→B→C retention protocol that full-state
injection `STATE_R4` met all frozen criteria while readout-pair arms did not -
the opposite of the two-task v21 result - but state-side phase-broken and
fixed-`P_inj` controls were absent. This v24 adds those controls at the same
130 active parameters and a scalar-readout injection arm (the readout-pair
difference of the injected vector added to the output scalar only, using the
same parameters). Fresh data/seeds; synthetic proxy only; no broad
H16/R18/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026131900`; model seeds `2026131901..1903`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  Three quadratic-basis tasks with fresh mixers: TaskA
  `[[1.0,-0.15,0.2],[0.1,0.95,-0.3],[-0.25,0.2,0.9]]`, TaskB
  `[[0.9,0.3,-0.2],[-0.25,1.0,0.15],[0.2,-0.3,1.05]]`, TaskC
  `[[0.95,0.2,-0.25],[-0.3,0.9,0.3],[0.15,-0.2,1.0]]`; targets `b@M` at
  active times `[1,3,5]`.
- Torch core width14, horizon6, fixed readout, task-channel input; sequential
  A→B→C with 2,000 updates per task; modules active from Phase2 on and at
  evaluation; Adam lr0.001, batch32, clip1.0, gate all3 outputs NMSE≤0.01 per
  task, CPU single thread per run (6 parallel workers).
- Arms (5×3=15): `BASELINE`; `STATE_R4`; `STATE_R4_BROKEN`;
  `STATE_R4_FIXED`; `SCALAR_READOUT_R4`. All module arms rank4 (130 sync
  params). New file `h16_sync_model_v24.CoupledSyncARCV24` extends frozen v21
  with `injection_location="scalar"`: the state is unchanged and at each read
  step the output gets `+(inj[12]-inj[13])/sqrt(2)`. `ARM_SPEC` mapping with
  construction asserts on n_phase, phase mode, injection location and
  `P_inj.requires_grad`.
- Records: final A/B/C val/test NMSE/pass/means, combined, all-three pass,
  params, sync params, injection location, phase diagnostics, overlap,
  Jaccard, effective neurons/paths, w_l1_mass, rank, checkpoint, CPU.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: A/B/C val/test pass counts, all-three pass count, medians A/B/C/combined test means, phase order/target error, overlap, Jaccard, effective neurons/paths, params, CPU.
- For each module arm vs `BASELINE`: `old_tasks_retained` iff median A and B < BASELINE with pass counts ≥; `acquisition_preserved` iff median C ≤ BASELINE and C pass≥; `composite_improved` iff all-three pass count ≥ BASELINE and median combined < BASELINE; `arm_supported` iff all three. Per-arm verdicts `H16V24_{ARM}_SUPPORTED`/`_NOT_SUPPORTED`.
- `state_specific` iff `STATE_R4` supported AND `STATE_R4_BROKEN` and `STATE_R4_FIXED` both NOT supported → `H16_STATE_SPECIFIC`; else `H16_STATE_NOT_SPECIFIC`.
- `scalar_effect` iff `SCALAR_READOUT_R4` supported AND its median combined < `STATE_R4` median → `H16_SCALAR_BETTER_THAN_STATE`; else `H16_SCALAR_NOT_BETTER_THAN_STATE`.
- `H16_STATE_INJECTION_V1_SUPPORTED` iff state_specific; else `_NOT_SUPPORTED`. No threshold changes after outcomes.

## Limits

Synthetic shared-basis three-task quadratic proxy, torch core width14
horizon6, state vs scalar-readout injection at rank4 (130 active) with
state-side phase-broken and fixed-`P_inj` controls, 5 arms×3 fresh seeds,
6,000 sequential updates (2,000 per task), 6 parallel CPU workers;
single-neuron ablation, boundary knockout and phase order/coupling proxies
only; verifier replays full training trajectories; no spectral proof, full
circuit equivalence, biological validation or economic movement cost; broad
H16/R18/final-target claim NOT_VERIFIED.

## Artifacts

`src/h16_sync_model_v24.py`, `src/h16v24_freeze.py`,
`src/h16v24_runner.py`, `src/h16v24_archive_manifest.py`,
`src/h16v24_verify.py`, config `configs/h16_sync_coupled_v24.json`,
`experiments/h16_sync_coupled_v24/`,
`reports/H16_SYNC_COUPLED_V24.md`.
