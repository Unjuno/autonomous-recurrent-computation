# H03/R09 anomaly-triggered activation plasticity v1 — preregistration

Status: fixed before any training run of this version. Date 2026-12-16
Asia/Tokyo. New separately preregistered study; does not modify prior H03
scheduled-freezing study. Bounded new learning attempts **18** (3 arms × 2
task-switch directions × 3 fresh seeds); ledger 1,445 -> **1,463/2,000**
(remaining 537).

## Question

Prior H03 v1 tested time-scheduled freezing (negative) and explicitly did not
implement anomaly detection. Does an error-triggered rule that re-enables
activation-shape coefficients `c` only when a phase-2 probe error exceeds a
fixed threshold preserve adaptation quality while remaining intermittent?

## Frozen design

- Fresh data seed `2026124500`; fresh model seeds `2026124501..4503`; width 14,
  horizon 6, K1 A2 anchored compact cubic spline (`src/model_kernel_v1.py`),
  active outputs at times 2,4,6 (columns 1,3,5), batch 32, total 6000 updates,
  phase 1 updates 1..3000, phase 2 updates 3001..6000, Adam lr 0.001, joint
  gradient norm clip 1.0, CPU.
- Fresh dataset: raw uniform[-1,1]^2 with train 2048 / validation 512 / test
  2048 / probe 512 (separate probe split); targets for `polynomial` and
  `nonpolynomial` families from the same frozen formulas as H03 v1. Stored
  externally with raw SHA256 in pre-run manifest.
- Two directions: `polynomial -> nonpolynomial` and `nonpolynomial ->
  polynomial`. Phase 1 trains both `W` and `c` on phase-1 family; phase 2
  input data stay uniform but targets switch to phase-2 family. Loss/invvar in
  each phase use that phase's training-target variance (zero-phase-2 change).
- Three arms (2 directions × 3 seeds = 6 runs per arm, 18 total):
  - **ALWAYS**: `W,c` updated every phase-1 and phase-2 step (control).
  - **FROZEN_PHASE2**: `W,c` updated phase 1; phase 2 updates `W` every step and
    freezes `c` (no anomaly adaptation).
  - **ANOMALY_TRIGGERED**: phase 1 as above; phase 2 updates `W` every step and
    updates `c` only while `anomaly_on` is true. `anomaly_on` is initialized
    after phase 1 as `mean probe NMSE_phase2 > tau`; then checked every 25
    phase-2 updates using the fixed 512-row phase-2 probe split (mean over
    active outputs with phase-2 invvar): `anomaly_on = probe_mean > tau`, so
    each crossing from false to true is a trigger event and crossing to false
    freezes `c` again. `tau = 0.05` fixed before training. Probe history,
    trigger events and phase-2 `c`-update step count are recorded.
- Validation phase-1 at 0,1000,2000,3000; phase-2 validation at
  3000,4000,5000,6000; final phase-2 test at 6000; phase-1 retention test at
  6000. Snapshots `c` at 0,3000,6000 and initial `W` saved externally.
- Independent verifier replays final phase-2 val/test and phase-1 retention
  from checkpoints, checks archive hashes, record grid, snapshot/trigger audit,
  and recomputes analysis/ledger. Failed attempts if any preserved separately
  without editing frozen files.

## Frozen decision rule

- Final phase-2 success of a run: status `ok` and final phase-2 validation and
  test all-output NMSE <= `0.01` (phase-1 retention reported separately).
- **Primary verdict** `H03_ANOMALY_PLASTICITY_SUPPORTED` iff all:
  1. trigger audit holds for all 6 ANOMALY_TRIGGERED runs: `trigger_events >= 1`
     and `0 < phase2_c_update_steps < 3000` (triggered then became frozen);
  2. ANOMALY_TRIGGERED final phase-2 test pass count >= 5/6;
  3. ANOMALY_TRIGGERED median final phase-2 test mean NMSE <=
     `1.25 * ALWAYS median + 1e-4`;
  4. ANOMALY_TRIGGERED final phase-2 test pass count >= FROZEN_PHASE2 final
     phase-2 test pass count.
  Otherwise `H03_ANOMALY_PLASTICITY_NOT_SUPPORTED`. All arms and retention
  reported; no threshold changes after results.

## Limits

One width (14), one base kernel (K1 A2), two synthetic target families, two
switch directions, three seeds, one fixed anomaly threshold/probe interval, CPU
only. This tests threshold-triggered activation-coefficient re-adaptation, not
reward-driven circuit reorganization, specialist circuits, basis formation, or
inference cost. Negative results do not rule out other anomaly detectors.
Remaining 537/2000 attempts.

## Artifacts

`src/h03a_freeze.py`, `src/h03a_runner.py`, `src/h03a_archive_manifest.py`,
`src/h03a_verify.py`, config `configs/h03_anomaly_plasticity_v1.json`,
`experiments/h03_anomaly_plasticity_v1/`, `reports/H03_ANOMALY_PLASTICITY_V1.md`.
