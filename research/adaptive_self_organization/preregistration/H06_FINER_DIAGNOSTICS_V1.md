# H06/R05/R12 finer-instrumentation predictor study v1: full loss series, time-evolving gradient subspace angles and sharpness proxies — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**10** (1 arm ×10 fresh seeds); prior cumulative ledger2,755 -> **2,765**
(no fixed cap).

## Scope

v15 showed initial-W spectrum does not predict joint outcomes and v16 showed
early trajectory statistics (cosine, validation losses, loss variance/spikes)
do not either (all exploratory, n=10). This v1 uses finer instrumentation on
the same frozen circuit: the **full per-step loss series**, **time-evolving
task-gradient subspace principal angles** (not just cosine), and a
**sharpness/curvature proxy** from Hessian-vector products at each 500-update
probe. It tests which feature predicts strict-gate passing vs failing seeds.
Synthetic proxy only; no broad H06/R05/R12/H16/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026131100`; model seeds `2026131101..1110` (10 seeds).
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  TaskA order_easy `[0.5u,0.5v,0.25(u+v)]` at read steps2/4/6; TaskB static
  mixer `[[0.9,0.2,-0.15],[-0.25,0.95,0.3],[0.1,-0.3,1.0]]`.
- Plain torch core width14, horizon6, fixed readout, task-channel input,
  196-param W; balanced joint `0.5 A+0.5 B` every update; Adam lr0.001,
  batch32, clip1.0; both-task validation gate every 250 updates (strict .01,
  epsilon .02/.05 recorded); single arm `JOINT_10K` (10,000 updates); CPU
  single thread per run (6 parallel workers).
- At every 500-update probe: separate `gA,gB` (create_graph), `cos_AB`,
  top-4 left singular subspaces → 4 principal angles and `proj(gB on U_A4)`;
  sharpness proxy = 2 power iterations on `H v` with `v` initialized
  deterministically as normalized ones and `H v = d/dW (g·v)` for
  `g=(gA+gB)/2` (vector detached between iterations).
- Full 10,000-step minibatch loss series stored per run.
- Records: updates run, first both-gate, final both-val, A/B val/test NMSE/
  pass/means, combined, epsilon flags, W0 spectrum, 20 probe entries
  (step, cos, val losses, angles, proj, sharpness), loss series, diagnostics,
  checkpoint, CPU.

## Frozen criteria and verdicts

- Preregistered features: `cos_500`, `cos_1000`, `cos_mean_early`,
  `valA_1000`, `valB_1000`, `val_ratio_1000`, `loss_max_1000`,
  `loss_var_1000`, `loss_spike_timing_1000` (argmax step), `loss_autocorr_1000`
  (lag-1), `loss_final_slope` (linear fit last 500 steps), `min_angle_500`,
  `min_angle_1000`, `proj_500`, `proj_1000`, `sharp_500`, `sharp_1000`.
- Spearman rho of each feature vs final combined test error (ties averaged);
  `best_feature`, `best_abs_rho`.
- `H06_FINE_DIAGNOSTIC_PREDICTOR_FOUND_EXPLORATORY` iff best_abs_rho >= .7;
  else `H06_FINE_DIAGNOSTIC_PREDICTOR_NOT_FOUND_EXPLORATORY`. Overall verdict
  equals this exploratory verdict. Descriptive pass/fail group means reported.
  Strict/epsilon counts, medians and CPU reported. No threshold changes after
  outcomes.

## Limits

Synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch
core width14 horizon6 196 params, 10K updates, 1 arm×10 fresh seeds, 6
parallel CPU workers; predictor analysis exploratory n=10; probes at 20
points; sharpness proxy is a 2-iteration deterministic HVP estimate, not an
exact eigenvalue; single-neuron ablation/boundary diagnostics only; verifier
replays full training trajectories including probes, sharpness and gate
checks; no full circuit equivalence, cumulative-capability proof,
language/KV-cache/scaled architecture, biological validation or economic
movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06fd_freeze.py`, `src/h06fd_runner.py`,
`src/h06fd_archive_manifest.py`, `src/h06fd_verify.py`,
config `configs/h06_finer_diagnostics_v1.json`,
`experiments/h06_finer_diagnostics_v1/`,
`reports/H06_FINER_DIAGNOSTICS_V1.md`.
