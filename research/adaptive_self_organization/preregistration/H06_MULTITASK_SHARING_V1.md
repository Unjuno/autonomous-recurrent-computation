# H06/R05 shared-model vs duplicated-model multi-task intervention v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered learning intervention. Bounded new learning attempts **9**
(3 groups × 3 fresh seeds); ledger 1,751 -> **1,760/2,000** (remaining 240).

## Scope

Operational circuit-sharing economics probe: compare duplicating computation
as two separate models (one per task) versus one task-conditioned shared model
for two composite tasks built from the same quadratic primitive basis. This
measures actual stored trainable parameters and total absolute wiring mass
(L1) alongside task quality; it is still a narrow fixed-width probe, not the
full duplicated-vs-transported information-cost economics or a solved H06/R05
definition. Broad H06/R05 and H04/H14/R12 remain NOT_VERIFIED.

## Frozen design

- Fresh data seed `2026125900`; fresh model seeds `2026125901..5903`; raw
  uniform[-1,1]² train2048/val512/test2048; shared quadratic basis
  `[0.5u²,0.5v²,0.5uv]`; two composite tasks from fixed matrices
  M1=[[1,0,0.5],[0,1,0.5],[0.5,-0.5,1]], M2=[[1,0.5,0],[0.5,1,0.5],[0,-0.5,1]];
  horizon6, active outputs2/4/6, batch32, 5000 updates, Adam lr0.001, clip1.0,
  gate all-output NMSE<=0.01, CPU single thread.
- Three groups ×3 seeds =9 runs:
  - `DEDICATED_A` (3): width14 K1 A2 model trained on task A only (308
    trainable params; fixed input x[:,0]=0.5u,x[:,1]=0.5v).
  - `DEDICATED_B` (3): same architecture trained on task B only.
  - `SHARED_TASK_COND` (3): same width14 K1 A2 model with fixed task-channel
    input x[:,2+task_id]=0.5 (task codes0/1; fixed readout/other dynamics
    unchanged), trained jointly on A+B for 5000 updates; each update computes
    one batch32 gradient for A and one for B, averages the two task gradients,
    and takes one Adam step (same per-task gradient budget as dedicated 5000
    updates each). Evaluated on A and B with respective task codes.
- Pre-run manifest hashes prereg/config/scripts/dataset; checkpoints/records
  external with archive manifest; independent verifier replays all 9
  checkpoints quality, diagnostics, params/wiring and verdicts/ledger.
- Measured sharing quantities per seed:
  `DEDICATED_total_params = params(A)+params(B)`, `SHARED_params = params(shared)`;
  `total_wiring_abs = sum|W|` summed across A and B checkpoints for dedicated,
  vs sum|W_shared| for shared; `task_pass_count` across 6 task-runs per seed
  group (A/B each 3 seeds); paired average test mean NMSE per seed
  `shared_avg = mean(shared_test_A,shared_test_B)`,
  `dedicated_avg = mean(dedicated_A_test,dedicated_B_test)`,
  ratio `shared_avg/dedicated_avg`.
- **Verdict (fixed):** `H06_MULTITASK_SHARING_SUPPORTED` iff:
  1. SHARED task-test pass count out of 6 >= DEDICATED task-test pass count
     out of 6;
  2. median paired ratio `shared_avg/dedicated_avg <=1.25` and at least2/3
     seeds have ratio<=1.25;
  3. SHARED trainable params <= DEDICATED total params AND SHARED median
     total_wiring_abs <= DEDICATED median total_wiring_abs.
  Otherwise `H06_MULTITASK_SHARING_NOT_SUPPORTED`. Report all groups, per-task
  metrics, wiring/params, CPU; no threshold changes after outcomes.

## Limits

One width14 K1 A2, two composite tasks sharing a fixed quadratic basis, 3
fresh seeds, 5000 updates, task-channel input extension, CPU only. Sharing
here is task-conditioned reuse of one small model/wiring table versus literal
duplication of two models; it does not measure build/duplication/move/transport
costs, contention, centralize-vs-decentralize economics or arbitrary task
pairs, and broad H06/R05/final targets remain NOT_VERIFIED. Remaining
240/2000 attempts.

## Artifacts

`src/h06ms_freeze.py`, `src/h06ms_runner.py`,
`src/h06ms_archive_manifest.py`, `src/h06ms_verify.py`,
config `configs/h06_multitask_sharing_v1.json`,
`experiments/h06_multitask_sharing_v1/`,
`reports/H06_MULTITASK_SHARING_V1.md`.
