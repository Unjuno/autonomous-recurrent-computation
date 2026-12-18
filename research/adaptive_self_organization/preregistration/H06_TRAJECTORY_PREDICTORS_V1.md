# H06/R05/R12 trajectory-level predictor study v1: early gradient alignment, validation losses and loss spikes for passing vs failing seeds — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**10** (1 arm ×10 fresh seeds); prior cumulative ledger2,745 -> **2,755**
(no fixed cap).

## Scope

v15 found initial-W gross spectrum does not predict joint-training outcomes
(exploratory), so seed variance is likely trajectory/optimization-driven. This
v1 records trajectory features on the same frozen circuit and tests whether
early features predict the final combined test error: separate task-gradient
cosine at every 500 updates, validation losses for both tasks at every 500
updates, and loss-spike statistics over the first 1,000 minibatch losses.
Exploratory-grade (n=10) preregistered predictors. Synthetic proxy only; no
broad H06/R05/R12/H16/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026131000`; model seeds `2026131001..1010` (10 seeds).
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  TaskA order_easy `[0.5u,0.5v,0.25(u+v)]` at read steps2/4/6; TaskB static
  mixer `[[0.95,-0.1,0.2],[0.15,1.0,-0.3],[-0.2,0.25,0.9]]`.
- Plain ARC-style torch core width14, horizon6, fixed readout, task-channel
  input, 196-param W; balanced joint `0.5 A+0.5 B` every update; Adam lr0.001,
  batch32, clip1.0; both-task validation gate every 250 updates (strict .01,
  epsilon .02/.05 recorded); single arm `JOINT_10K` (10,000 updates); CPU
  single thread per run (6 parallel workers).
- Trajectory recording every 500 updates (after the optimizer step): separate
  `gA,gB` from the current A/B minibatches via autograd.grad, `cos_AB`,
  validation mean NMSE for A and B. First 1,000 minibatch losses stored for
  `loss_var_1000` and `loss_spike_count_1000` (count above mean+3 std).
- Records: updates run, first both-gate update, final both-val pass, A/B val/
  test NMSE/pass/means, combined, epsilon flags, initial spectrum, trajectory
  list of 20 points, loss variance/spike count, diagnostics, checkpoint, CPU.

## Frozen criteria and verdicts

- Preregistered early features at step≤1,000: `cos_500`, `cos_1000`,
  `cos_mean_early`, `valA_1000`, `valB_1000`, `valB_1000/valA_1000`,
  `loss_spike_count_1000`, `loss_var_1000`.
- Spearman rho of each feature vs final combined test error across the 10
  seeds (ties averaged). `best_abs_rho` = max |rho|; `best_feature` = argmax.
- `H06_TRAJECTORY_PREDICTOR_FOUND_EXPLORATORY` iff best_abs_rho >= .7; else
  `H06_TRAJECTORY_PREDICTOR_NOT_FOUND_EXPLORATORY`. Overall verdict equals
  this exploratory verdict. Descriptive group means for strict both-val
  passing vs failing seeds are reported. Strict/epsilon pass counts, medians
  and CPU reported. No threshold changes after outcomes.

## Limits

Synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch
core width14 horizon6 196 params, 10K updates, 1 arm×10 fresh seeds, 6
parallel CPU workers; predictor analysis is exploratory with n=10; trajectory
probes at 20 points only; single-neuron ablation/boundary and one-point
gradient diagnostics only; verifier replays full training trajectories
including trajectory probes and gate checks; no full circuit equivalence,
cumulative-capability proof, language/KV-cache/scaled architecture, biological
validation or economic movement cost; broad H06/R05/R12/H16/final-target
claim NOT_VERIFIED.

## Artifacts

`src/h06tp_freeze.py`, `src/h06tp_runner.py`,
`src/h06tp_archive_manifest.py`, `src/h06tp_verify.py`,
config `configs/h06_trajectory_predictors_v1.json`,
`experiments/h06_trajectory_predictors_v1/`,
`reports/H06_TRAJECTORY_PREDICTORS_V1.md`.
