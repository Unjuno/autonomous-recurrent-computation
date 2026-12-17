# H06/R05/H08/R07/R12 RL-adaptive rehearsal blending for three-task cumulative acquisition v1 — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**18** (6 arms ×3 fresh seeds); prior cumulative ledger2,261 -> **2,279**
(no fixed cap).

## Scope

`h06_rl_movement_scheduling_v1` just showed all arms catastrophically forgot
TaskA during sequential A→B learning even with L1 movement-cost penalties;
`h06_rl_task_scheduling_v1` tested only from-scratch two-task scheduling.
This v1 asks whether an RL controller can adapt **rehearsal blending** across
three sequentially arriving shared-basis tasks (A→B→C) — choosing among
current-task-only, equal-joint replay, and current-weighted joint replay at
each block — to preserve cumulative retention of all three tasks and beat
three fixed schedules. Fresh task matrices/seeds; narrow synthetic proxy only;
no full circuit-level/cumulative-capability, unknown-primitive, build/
transport/contention economics, language/KV-cache/scaled-architecture,
biological or broad H06/R05/H08/R07/R12/final-target claim.

## Frozen task and model

- Fresh data seed `2026128300`; fresh model/policy seeds `2026128301..8303`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  Shared latent basis `b=[0.5u²,0.5v²,0.5uv]`; new full-rank mixers
  TaskA `[[1.0,0.1,-0.2],[-0.1,1.0,0.35],[0.3,-0.25,1.0]]`,
  TaskB `[[0.9,0.35,0.15],[-0.35,1.0,0.2],[0.1,0.3,1.05]]`,
  TaskC `[[0.85,-0.15,0.45],[0.25,0.95,-0.3],[0.35,0.15,1.0]]`; targets `b@M`
  at active times `[1,3,5]`. Shared ARC model width14 K1 A2 horizon6 with
  task-channel input x[0]=.5u, x[1]=.5v, x[2+task_id]=.5 (task_id A=0,B=1,
  C=2), fixed readout, params W196+C112=308, analytic MAC1176/example.
  Adam lr0.001, batch32, clip1.0, CPU single thread per run (independent runs
  may execute in parallel; per-run CPU timing). Dataset raw SHA256 in pre-run
  manifest.
- **Training protocol:** Phase1 trains TaskA from scratch for **2,500
  updates**. Then Stage2 adds TaskB with **10 blocks ×200 updates** and Stage3
  adds TaskC with **10 blocks ×200 updates** (20 decisions, total6,500
  updates; Adam state kept). At each block with `current` = B (Stage2) or C
  (Stage3) and `seen` = tasks up to current:
  - action0 `CURRENT_ONLY`: gradient is current-task gradient only;
  - action1 `EQUAL_JOINT`: sample one minibatch per seen task, average all
    seen-task gradients equally;
  - action2 `CURRENT_WEIGHTED_JOINT`: current-task gradient weight2 and each
    previously seen task weight1, normalized by sum of weights (Stage2:
    `(2gB+gA)/3`; Stage3: `(2gC+gA+gB)/4`).
  Actions per block 0/1/2 are the control. During meta-training, actions are
  sampled from the policy; during greedy held-out evaluation, argmax action
  is used.
- Probe state 8-dim `[log1p(qA),log1p(qB),log1p(qC), stage(0 for Stage2,1 for
  Stage3), block/blocks, onehot(prev_action)_3]`; qA,qB,qC are mean probe
  NMSE per task. Reward at each block is `log((J_before+1e-6)/(J_after+1e-6))`
  where `J=(qA+qB)/2` in Stage2 and `J=(qA+qB+qC)/3` in Stage3. Policy MLP
  state8→32→32→3 Tanh actor+critic, Adam lr0.003, gamma0.95, entropy0.01,
  xavier init. RL meta-training 50 episodes/seed, each from fresh model init
  `initial_w(width, meta_seed)` with `meta_seed=seed+100000+ep*101` and RNG
  `meta_seed+900000`; then greedy evaluation on a fresh held-out episode
  `initial_w(width, seed)` and RNG `seed+900000`.
- Arms (6×3=18 runs): `FIXED_CURRENT_ONLY`, `FIXED_EQUAL_JOINT`,
  `FIXED_CURRENT_WEIGHTED` run one evaluation episode with constant
  action0/1/2; `REINFORCE`, `A2C`, `PPO` train/save policies and use greedy
  evaluation actions; PPO uses episodes_per_update5, epochs4, clip0.2. All
  arms share paired initial weights for each seed.

## Frozen criteria and verdicts

- Final metrics on held-out test and validation for Tasks A,B,C: per-output
  NMSE (gate all three outputs NMSE≤0.01 per task), task means, combined mean
  average of the three task means, task pass count per run (0–3), final probe
  values, action sequences across 20 stage blocks (per seed).
- Summary per arm over3 seeds: val/test task pass counts (sum over 3 tasks×3
  seeds, max9), all-tasks-pass run count (max3), medians of TaskA/B/C test
  means, combined test mean, combined val mean, action sequences by seed,
  params308/MAC1176, median CPU.
- For each RL arm compare against each fixed baseline independently:
  `beats_{baseline}` true iff RL `task_test_pass_count >= baseline
  task_test_pass_count` AND median combined test mean < baseline median.
  `arm_supported` iff beats all three fixed baselines. Per-arm verdict
  `H06_RL_{ARM}_REHEARSAL_SCHEDULING_SUPPORTED` iff arm_supported else
  `_NOT_SUPPORTED`. Overall
  `H06_RL_REHEARSAL_SCHEDULING_SUPPORTED` iff at least one RL arm supported;
  else `_NOT_SUPPORTED`. Descriptive learning/retention diagnostics are
  reported; no post-hoc threshold changes.

## Limits

Synthetic shared-basis three-task quadratic proxy, one width14 K1 A2 model308
params, Phase1 2,500 updates + Stage2/Stage3 10 blocks×200 each total6,500,
three fixed action modes and RL policies, 50 meta-episodes per RL seed, 3
fresh seeds, CPU/NumPy ARC vs PyTorch policy, probe-state MDP and behavioral
NMSE retention only; verifier replays all evaluation episodes from saved
policy/model checkpoints but does not re-run meta-training trajectories
independently. No circuit-level ablation/equivalence or cumulative-capability
proof, unknown primitive discovery, build/transport/contention economics,
language/KV-cache/scaled architecture, biological validation or broad
H06/R05/H08/R07/R12/final-target claim.

## Artifacts

`src/h06rr_freeze.py`, `src/h06rr_runner.py`,
`src/h06rr_archive_manifest.py`, `src/h06rr_verify.py`,
config `configs/h06_rl_rehearsal_scheduling_v1.json`,
`experiments/h06_rl_rehearsal_scheduling_v1/`,
`reports/H06_RL_REHEARSAL_SCHEDULING_V1.md`.
