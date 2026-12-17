# H06/R05 RL-adaptive movement-cost scheduling for sequential task retention and reuse v1 — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**18** (6 arms ×3 fresh seeds); prior cumulative ledger2,243 -> **2,261**
(no fixed cap).

## Scope

Prior `h06_rl_task_scheduling_v1` showed narrow task-schedule gains, while
fixed strong movement-cost/wiring penalties degraded task quality
(`h06_sharing_intervention_v1`) and RL basis-transfer scheduling was negative
(`h08_rl_basis_transfer_v5`). This v1 asks whether an RL controller can adapt
an explicit **L1 weight-movement cost coefficient** during sequential
TaskA→TaskB learning of a shared dense recurrent model, preserving TaskA
retention while acquiring TaskB, compared with fixed zero/moderate/strong
movement-cost baselines. Fresh synthetic task matrices/seeds; narrow proxy
only; no full circuit/movement economics, biological, language, KV-cache or
broad H06/R05/H08/R07/final-target claim.

## Frozen task and model

- Fresh data seed `2026128200`; fresh model/policy seeds `2026128201..8203`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  Shared latent basis `b=[0.5u²,0.5v²,0.5uv]`; new full-rank mixers
  TaskA `M_A=[[1,0.2,0.4],[-0.3,1,0.5],[0.4,-0.2,1]]`, TaskB
  `M_B=[[0.8,0.5,-0.2],[-0.4,0.9,0.3],[0.2,0.4,1.1]]`; targets `b@M_A` and
  `b@M_B` at active times `[1,3,5]`. Shared ARC model width14 K1 A2 horizon6
  with task-channel input: x[0]=.5u, x[1]=.5v, x[2+task_id]=.5, hidden size14,
  prior `A2` adaptive kernel, fixed readout, params W196+C112=308, analytic
  MAC1176/example. Adam lr0.001, batch32, clip1.0, CPU single thread per run
  (independent runs may execute in parallel processes; per-run CPU timing).
  Dataset raw SHA256 in pre-run manifest.
- **Training protocol:** Phase1 trains TaskA from scratch for **3,000 updates**
  (shared model W,c, Adam state kept). Record weights `W_pre,C_pre` after
  Phase1 and probe losses qA,qB. Phase2 trains TaskB for **10 blocks ×300
  updates =3,000 updates** (total6,000), loss TaskB NMSE plus
  `mu_t * mean|W − W_pre|`; L1 gradient added to W is
  `mu_t * sign(W − W_pre)/(width²)`. Actions map to movement-cost coefficients
  `mu ∈ {0.0, 0.05, 0.5}`. State 7-dim
  `[log1p(qA),log1p(qB),log1p(mean|W−W_pre|),block/blocks,
  onehot(prev_action)_3]`; combined probe objective `J=0.5*(qA+qB)`; reward
  `log((J_before+1e-6)/(J_after+1e-6))`. Policy MLP state7→32→32→3 Tanh with
  actor+critic heads, Adam lr0.003, gamma0.95, entropy0.01, xavier init.
  RL meta-training 50 episodes/seed, fresh model init `initial_w(width,
  meta_seed)` with `meta_seed=seed+100000+ep*101` and RNG
  `meta_seed+900000`; then greedy evaluation on a fresh held-out episode with
  init seed `seed` and RNG `seed+900000`.
- Arms (6×3=18 runs): fixed baselines `FIXED_FREE` (mu0), `FIXED_MID`
  (mu0.05), `FIXED_STRONG` (mu0.5) run one evaluation episode with constant
  action/coefficient; RL arms `REINFORCE`,`A2C`,`PPO` additionally train/save
  a policy checkpoint and use greedy actions on evaluation; PPO uses
  episodes_per_update5, epochs4, clip0.2. All arms share paired initial weights
  for the same seed.

## Frozen criteria and verdicts

- Final metrics after Phase2 on held-out test and validation for TaskA and
  TaskB: per-output NMSE (gate all three outputs NMSE≤0.01 per task),
  val/test task means, combined mean `0.5*(A_mean+B_mean)`, task pass count
  per run (0–2), movement diagnostics `mean|W−W_pre|` (L1), L2 movement,
  `mean|C−C_pre|`, `mean|W|`, probe A retention ratio
  `final_probe_A/phase1_probe_A`, action schedule.
- Summary per arm over3 seeds: val/test task pass counts (sum over tasks &
  seeds, max6), both-tasks-pass run count (max3), medians of TaskA/B test
  means, combined test mean, combined val mean, movement L1/L2, wiring L1
  mass, C movement, probe retention ratio, action sequences by seed,
  params308/MAC1176, median CPU.
- For each RL arm compare against each fixed baseline independently:
  `beats_{baseline}` true iff RL `task_test_pass_count >= baseline
  task_test_pass_count` AND median combined test mean < baseline median.
  `arm_supported` iff beats all three fixed baselines (`FIXED_FREE`,
  `FIXED_MID`, `FIXED_STRONG`). Per-arm verdict
  `H06_RL_{ARM}_MOVEMENT_SCHEDULING_SUPPORTED` iff arm_supported else
  `_NOT_SUPPORTED`. Overall
  `H06_RL_MOVEMENT_COST_SCHEDULING_SUPPORTED` iff at least one RL arm is
  supported; else `_NOT_SUPPORTED`. Descriptive movement diagnostics and
  TaskA retention are reported; no post-hoc threshold changes.

## Limits

Synthetic shared-basis two-task quadratic proxy, one width14 K1 A2 model308
params, Phase1 3,000 updates + Phase2 10 blocks×300=3,000 updates total6,000,
three discrete L1 movement-cost levels {0,0.05,0.5}, 50 meta-episodes per RL
seed, 3 fresh seeds, CPU/NumPy ARC vs PyTorch policy, probe-state MDP and
weight-movement proxy only; verifier replays all evaluation episodes from
saved policy/model checkpoints but does not re-run meta-training trajectories
independently. No build/transport/contention economics, full circuit sharing
or causal circuit equivalence, unknown primitives, language/KV-cache/scaled
architecture, biological validation or broad H06/R05/H08/R07/final-target
claim.

## Artifacts

`src/h06rlm_freeze.py`, `src/h06rlm_runner.py`,
`src/h06rlm_archive_manifest.py`, `src/h06rlm_verify.py`,
config `configs/h06_rl_movement_scheduling_v1.json`,
`experiments/h06_rl_movement_scheduling_v1/`,
`reports/H06_RL_MOVEMENT_SCHEDULING_V1.md`.
