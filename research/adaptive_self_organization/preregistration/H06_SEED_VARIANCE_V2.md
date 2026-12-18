# H06/R05/R12 seed-variance study v2: twenty seeds and a preregistered three-feature subset for multivariate analysis — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**20** (1 arm ×20 fresh seeds); prior cumulative ledger2,798 -> **2,818**
(no fixed cap).

## Scope

v15/v16/v17 found no univariate predictor of joint-training outcomes, and
`h06_mv_predictor_v1` showed a 17-feature multivariate ridge does not
generalize under leave-one-out at n=10 (rho −.139, R² −1.10). This v2 increases
the seed count to 20 and preregisters a **three-feature subset**
{loss_autocorr_1000, loss_final_slope, cos_mean_early} (the three largest
|univariate rho| signals in v17; selected from prior data, so explicitly
exploratory) to make the multivariate LOO analysis better determined. It also
re-tests the 17 univariate rhos at n=20. Synthetic proxy only; no broad
H06/R05/R12/H16/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026131400`; model seeds `2026131401..1420` (20 seeds).
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  TaskA order_easy `[0.5u,0.5v,0.25(u+v)]` at steps2/4/6; TaskB static mixer
  `[[0.9,-0.2,0.15],[0.25,0.95,-0.1],[-0.15,0.3,1.0]]`.
- Plain ARC-style torch core width14, horizon6, fixed readout, task-channel
  input, 196-param W; balanced joint `0.5 A+0.5 B` every update; Adam lr0.001,
  batch32, clip1.0; both-task validation gate every 250 updates (strict .01,
  epsilon .02/.05 recorded); single arm `JOINT_10K` (10,000 updates); CPU
  single thread per run (6 parallel workers).
- Trajectory probes every 500 updates (separate gA/gB with create_graph →
  cos, top-4 principal angles/proj, deterministic 2-iteration sharpness) and
  full loss series; same instrumentation as `h06_finer_diagnostics_v1`.
- Records: final A/B val/test NMSE/pass/means, combined, epsilon flags, W0
  spectrum, 20 probe entries, loss series, diagnostics, checkpoint, CPU.

## Frozen criteria and verdicts

- Features (17) exactly as v17. Univariate Spearman vs final combined error
  at n=20; `best_univariate` and `best_abs_rho_uni`.
- Multivariate: three-feature subset {loss_autocorr_1000, loss_final_slope,
  cos_mean_early}, z-scored, ridge lambda=1.0, **leave-one-out CV** over 20
  seeds; LOO Spearman and R².
- `H06_UNIVARIATE_PREDICTOR_FOUND_EXPLORATORY` iff best_abs_rho_uni >= .7;
  `H06_MULTIVARIATE_3FEAT_SUPPORTED_EXPLORATORY` iff LOO Spearman >= .7 AND
  LOO R² > 0.
- Overall `H06_SEED_VARIANCE_V2_SUPPORTED` iff the multivariate 3-feature
  criterion holds; else `_NOT_SUPPORTED`. Strict/epsilon pass counts, medians
  and CPU reported. No threshold changes after outcomes.

## Limits

Synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch
core width14 horizon6 196 params, 10K updates, 1 arm×20 fresh seeds, 6
parallel CPU workers; feature subset selected from prior v17 data (exploratory
by construction); LOO at n=20 still moderate variance; probes at 20 points;
single-neuron ablation/boundary diagnostics only; verifier replays full
training trajectories; no full circuit equivalence, cumulative-capability
proof, language/KV-cache/scaled architecture, biological validation or
economic movement cost; broad H06/R05/R12/H16/final-target claim
NOT_VERIFIED.

## Artifacts

`src/h06sv_freeze.py`, `src/h06sv_runner.py`,
`src/h06sv_archive_manifest.py`, `src/h06sv_verify.py`,
config `configs/h06_seed_variance_v2.json`,
`experiments/h06_seed_variance_v2/`,
`reports/H06_SEED_VARIANCE_V2.md`.
