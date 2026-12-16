# H06/R05 partial circuit-sharing via shared core plus task-specific low-rank corrections v2 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered bounded pilot. Bounded new learning attempts **18** (6
configuration runs × 3 fresh seeds); ledger 1,901 -> **1,919/2,000** (remaining
81).

## Scope and change from prior sharing pilots

Prior `h06_sharing_intervention_v1` tested a rank7 factorization within each
single task and an L1 wire penalty; prior `h06_multitask_sharing_v1` compared
literal two-model duplication vs one fully task-conditioned shared model and
found shared quality ratio median 8.03 (>1.25). This new intervention tests
**partial sharing across two tasks**: a shared core matrix `W0` plus
task-specific low-rank corrections `Delta_t = U_t V_t` of ranks 1/2/4. All
groups receive the same task-channel input encoding so task identity is
available uniformly; only parameter/wiring sharing differs. Still a synthetic
two-task width14 K1 A2 pilot, not biological movement-cost or broad H06/R05
verification.

## Frozen task and input

- Fresh data seed `2026126600`; fresh model seeds `2026126601..6603`. Raw
  inputs `(u,v)` i.i.d. uniform[-1,1]^2: train2048, validation512, test1024.
  Dataset raw SHA256 in pre-run manifest.
- Shared quadratic basis `b(u,v)=[0.5u²,0.5v²,0.5uv]`; taskA targets `b @ M1`
  and taskB targets `b @ M2` with fixed
  `M1=[[1,0,0.5],[0,1,0.5],[0.5,-0.5,1]]`,
  `M2=[[1,0.5,0],[0.5,1,0.5],[0,-0.5,1]]`. Same construction as prior
  multi-task pilot but fresh data seed and new partial-sharing interventions.
- Input encoding for width14 and task_id 0/1:
  `x[:,0]=0.5u`, `x[:,1]=0.5v`, `x[:,2+task_id]=0.5`. Active output times
  `[1,3,5]` (zero-based indices) over horizon6; gate all 3 active NMSE≤0.01.
- Training: 5000 updates, batch32, Adam lr0.001, global gradient-norm clip1.0,
  CPU single thread; pre-activation/adaptive kernel `A2` via frozen
  `model_kernel_v1`.

## Frozen models (6 configurations ×3 seeds =18 runs)

- `DEDICATED_A`, `DEDICATED_B`: separate model `(W_t,c_t)` trained on one task
  only, params per model `width²+width*8=196+112=308`; pair total616. Counted
  as two physical circuits for parameter/wiring accounting.
- `FULL_SHARED`: one `(W0,c)` shared by both tasks with task-channel input;
  params308; one physical circuit.
- `PARTIAL_R1`, `PARTIAL_R2`, `PARTIAL_R4`: shared core `(W0,c)` plus
  task-specific `Delta_t=U_tV_t`, `U_t` width×r, `V_t` r×width initialized
  N(0,0.05²); `W_t=W0+Delta_t` used for task t. Physical params:
  `width²+width*8 + 2*(2*width*r)` = 364 (r1), 420 (r2), 532 (r4), all <616.
  Training objective is average of taskA/taskB batch NMSE; gradients:
  `gW0=0.5(gW_A+gW_B)`, `gc=0.5(gc_A+gc_B)`,
  `gU_t=0.5*gW_t@V_t.T`, `gV_t=0.5*U_t.T@gW_t`. Optimizer state on unique
  physical arrays only.
- Physical wiring accounting: sum of absolute values over unique stored
  weight arrays (dedicated pair = |W_A|+|W_B|; full shared = |W0|; partial =
  |W0|+|U_A|+|V_A|+|U_B|+|V_B|). Effective per-task matrix sums are reported
  descriptively, not used to inflate shared physical cost.
- Pre-run manifest hashes prereg/config/scripts/kernel/core/dataset;
  checkpoints/records external with archive manifest; independent verifier
  replays all18 checkpoints, reconstructs partial `W_t`, verifies NMSE/pass,
  params, physical wiring and per-seed comparison metrics.

## Frozen criteria and verdicts

For each shared/partial group vs dedicated pair per fresh seed:
`dedicated_avg=0.5*(test_mean_A+test_mean_B)`, `shared_avg=0.5*(S_A+S_B)`,
`ratio=shared_avg/dedicated_avg`, task pass counts out of 6 across 3 seeds.

- `quality_non_inferior`: shared task pass count ≥ dedicated task pass count
  (out of6) AND median of the 3 seed ratios ≤1.25.
- `resource_reduction`: shared params ≤0.8×dedicated pair params (616) AND
  median physical wiring L1 sum ≤0.8×median dedicated pair wiring L1 sum.
- `group_supported` iff both true.
- Primary group **PARTIAL_R2**: primary verdict
  `H06_PARTIAL_SHARING_SUPPORTED` iff R2 group_supported else
  `H06_PARTIAL_SHARING_NOT_SUPPORTED`. Exploratory group verdicts reported for
  R1, R4, FULL_SHARED with same criteria; all medians/ratios/parameter/wiring
  counts and CPU recorded; no thresholds changed after outcomes.

## Limits

One width14 K1 A2, two synthetic composite tasks sharing a quadratic basis,
3 fresh seeds, 5000 updates, task-channel input, CPU only; sharing is
physical parameter/wiring reduction via low-rank corrections, not explicit
build/transport/movement economics, contention, arbitrary task families or
biological validation. Broad H06/R05 and final targets remain NOT_VERIFIED.
Remaining81/2000 attempts.

## Artifacts

`src/h06ps_freeze.py`, `src/h06ps_runner.py`,
`src/h06ps_archive_manifest.py`, `src/h06ps_verify.py`,
config `configs/h06_partial_sharing_v2.json`,
`experiments/h06_partial_sharing_v2/`, `reports/H06_PARTIAL_SHARING_V2.md`.
