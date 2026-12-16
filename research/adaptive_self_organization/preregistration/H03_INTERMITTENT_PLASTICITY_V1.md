# H03/R09 intermittent activation plasticity v1 — preregistration

Status: fixed before any training run of this version. Date 2026-12-16
Asia/Tokyo. New separately preregistered version. It does not alter any prior
study. Bounded new learning attempts: **36** (global ledger 1,244 -> 1,280 of
2,000; remaining 720).

## Question

The source H03/R09 idea proposes intermittent structural plasticity:
explore actively early, freeze when stable, and re-adapt only intermittently.
Can freezing the per-neuron activation-shape coefficients `c` after an initial
exploration phase, with `W` still trained, preserve final quality, and does a
scheduled re-adaptation interval behave differently from permanent freezing?
This is a narrow operational test of activation-coefficient scheduling on
frozen task families; no anomaly detector is implemented (re-adaptation is
time-scheduled, not triggered by detected degradation).

## Frozen design

- Fresh data seed `2026122700`; fresh model seeds `2026122701..2703` (disjoint
  from all prior studies). Width `N=14`, horizon `T=6`, K1 A2 anchored compact
  cubic spline (`src/model_kernel_v1.py`), active output times 2,4,6 (columns
  1,3,5), batch 32, 6,000 updates, no early stopping, Adam lr 0.001, beta
  0.9/0.999, eps 1e-8, joint gradient norm clip 1.0 over active gradients.
- Fresh dataset generated like kernel-v1 (`raw` uniform[-1,1]^2, train 2048 /
  validation 512 / test 2048; targets from the frozen four family formulas),
  stored externally at `~/ARC_Library/ARC_AOS_h03_plasticity_v1/data/h03_dataset.npz`
  with raw SHA256 in the pre-run manifest.
- 12 data arms: 4 families (`polynomial`, `nonpolynomial`, `recurrent`,
  `mixed`) × 3 seeds, each trained under 3 schedules = 36 runs:
  - **ALWAYS**: `W` and `c` updated at every update 1..6000 (control).
  - **FROZEN_AFTER_1000**: `W` and `c` updated 1..1000; `c` frozen for
    1001..6000 while `W` continues every update.
  - **PERIODIC_1000**: `W` and `c` updated 1..1000, `c` frozen 1001..3000,
    `c` re-adapted 3001..4000, `c` frozen 4001..6000; `W` every update.
- While `c` is frozen, gradients are computed with `compute_grad_c=False`;
  `c` Adam moments are retained and continue if re-adapted. Random minibatch
  indices use `numpy.random.default_rng(seed+900000)`.
- Validation NMSE evaluated at updates 0, 1000, 3000, 4000, 6000; final test
  NMSE at update 6000 (all three outputs, train-variance inverse-variance
  normalization as kernel-v1). Snapshot `c` at 0/1000/3000/4000/6000 and final
  `W,c` saved in external NPZ; external records/checkpoints hashed in
  `archive_manifest.csv`.

## Frozen decision rule

- Success of an individual run: status `ok` and final validation and final
  test all-output NMSE <= `0.01`.
- **Primary verdict** `H03_INTERMITTENT_PLASTICITY_SUPPORTED` iff:
  1. FROZEN_AFTER_1000 final test pass count >= 11/12; and
  2. FROZEN_AFTER_1000 median final mean test NMSE <= `1.25 * ALWAYS median
     final mean test NMSE + 1e-4`; and
  3. FROZEN_AFTER_1000 final test pass count >= ALWAYS final test pass count.
  Otherwise `H03_INTERMITTENT_PLASTICITY_NOT_SUPPORTED`.
- Schedule audits (independent verifier): frozen arms must have exactly equal
  `c` snapshots during frozen windows; PERIODIC must change `c` in 3001..4000;
  ALWAYS must update `c` after 1000; `W` must change in all arms.
- Report all arms (including PERIODIC), quality, CPU/wall medians, and every
  failure. No threshold is changed after results.

## Limits and non-claims

One width (14), one base method (A2 K1), four synthetic families, three seeds,
6,000 updates, one CPU/backend. PERIODIC is time-scheduled, not anomaly-
triggered; the study does not verify reward-driven structural reorganization,
specialist circuits, basis formation, or inference improvement. Positive
quality preservation under freezing would be a narrow H03/R09 operational
result; negative would not rule out other intermittent-plasticity designs.
`arc/core.py` unchanged; any new study must be a new separately preregistered
version within remaining budget.
