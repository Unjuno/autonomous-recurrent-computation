# H06/R05 reinforcement-learning task scheduling for shared-circuit interference mitigation v1 — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new experiment grid
**15 runs** (5 arms ×3 fresh seeds); prior cumulative ledger2,045 -> **2,060**
(no fixed cap).

## Scope and motivation

Prior H06 multitask sharing with a single fully shared task-conditioned model
passed task gate but degraded median quality ratio8.03 vs dedicated models;
partial sharing v2 later found a narrow rank2 win. User directed exploring
reinforcement-learning methods as potentially effective. This v1 tests whether
a meta-RL controller can schedule which task(s) to train each block inside one
shared ARC model to reduce A/B interference, compared to fixed joint-gradient
and alternating-task baselines. Still a synthetic two-task width14 K1 A2
proxy, not full movement-cost economics or broad H06/R05 verification.

## Frozen task, model, data

- Fresh data seed `2026127300`; fresh model/policy seeds `2026127301..7303`.
- Two tasks share quadratic basis `b(u,v)=[0.5u²,0.5v²,0.5uv]` with fixed
  mixers `M1=[[1,0,0.5],[0,1,0.5],[0.5,-0.5,1]]`,
  `M2=[[1,0.5,0],[0.5,1,0.5],[0,-0.5,1]]`; raw uniform[-1,1]^2 train2048,
  probe512, validation512, test2048. Dataset raw SHA256 in pre-run manifest.
- One shared ARC model `(W,c)` width14 K1 A2 horizon6, active times
  `[1,3,5]`, task-channel input `x[:,2+task_id]=0.5`; batch32, Adam lr0.001,
  clip1.0, CPU single thread; W orthogonal from seed, c zeros. Shared params
  308 vs duplicated pair616. Ten decision blocks ×200 updates=2,000 updates
  per evaluation episode; action at each block is:
  - `0=TASK_A`: 200 updates using taskA gradients only.
  - `1=TASK_B`: 200 updates using taskB gradients only.
  - `2=JOINT`: each update samples batch64? no batch32 per task and updates
    with average of taskA/taskB gradients (as prior shared model).
- Probe state for RL: `J_A,J_B` mean active-output probe NMSE for tasks A/B;
  state vector `[log1p(J_A), log1p(J_B), block/(blocks-1), prev_action_onehot(3)]`
  (6 dims; prev one-hot zeros at block0). Combined objective
  `J=0.5*(J_A+J_B)`; block reward `log((J_before+1e-6)/(J_after+1e-6))`.
- Final evaluation of shared model on validation/test at fixed active times
  `[1,3,5]`: per-task mean of3 output NMSE, combined mean average of tasks;
  task test pass iff all3 output NMSE≤0.01; pass count out of6 across3 seeds
  ×2 tasks.

## Frozen arms (5×3 fresh seeds=15 runs)

- `JOINT`: action2 every block; no RL (prior uniform joint baseline).
- `ALTERNATE`: action0 at even blocks, action1 at odd blocks; no RL.
- `REINFORCE`, `A2C`, `PPO`: meta-RL policy over3 actions. Policy MLP
  6→32 tanh→32 tanh→3 logits; critic linear32→1 for A2C/PPO. For each RL
  replicate train over **50 meta-training episodes**; episode e uses fresh
  shared-model initial seed `model_seed+100000+e*101` and minibatch RNG
  `episode_seed+900000`; policy RNG deterministic from
  `torch.manual_seed(model_seed)`. Reward uses probe only.
  - REINFORCE: stochastic Categorical action, returns-to-go gamma0.95,
    moving-average baseline, entropy0.01, Adam policy lr0.003, clip1.
  - A2C: one-step contextual TD reward−V, gamma0.95 terminal next-value0,
    actor `-logp*td.detach()`, critic0.5×td², entropy0.01.
  - PPO: rollouts of5 episodes(50 transitions), returns gamma0.95,
    normalized return−V advantages,4 epochs full-batch, clip0.2, critic0.5,
    entropy0.01.
  Evaluate deterministic greedy policy on held-out episode seed=`model_seed`,
  minibatch RNG=`model_seed+900000`; save shared model and policy checkpoints.
- Baselines likewise train one held-out evaluation episode with shared model
  seed=`model_seed`, same blocks/updates/RNG formula. Test never used for
  policy choices/reward.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: task test pass count out of6, median combined
  final test mean NMSE (average taskA/taskB mean), median task validation
  means, median per-task test means, action sequences/selected schedules.
- For each RL arm A:
  `beats_joint` true iff pass count(A) >= pass count(JOINT) AND
  median combined test NMSE(A) < median(JOINT);
  `beats_alternate` true iff pass count(A) >= pass count(ALTERNATE) AND
  median(A) < median(ALTERNATE); `arm_supported` iff both.
- Verdicts `H06_RL_REINFORCE_SCHEDULING_SUPPORTED`/`...NOT_SUPPORTED`,
  `H06_RL_A2C_SCHEDULING...`, `H06_RL_PPO_SCHEDULING...`; overall
  `H06_RL_TASK_SCHEDULING_SUPPORTED` iff at least one RL arm supported, else
  `H06_RL_TASK_SCHEDULING_NOT_SUPPORTED`. Report all medians/pass counts,
  action schedules, episode returns, CPU; no threshold changes after outcomes.

## Limits

Synthetic two-task quadratic-basis width14 K1 A2, one shared model308 params,
10 blocks×200 updates=2,000 updates/episode,3-actions scheduling MDP,50
meta-training episodes per RL seed,3 fresh seeds, CPU/NumPy ARC vs PyTorch
policy, probe-state MDP only; no explicit build/transport/movement economics,
contention, arbitrary task families, biological validation, broad H06/R05,
language, theorem or final-target claim. Prior broad claims remain
NOT_VERIFIED.

## Artifacts

`src/h06rl_freeze.py`, `src/h06rl_runner.py`, `src/h06rl_archive_manifest.py`,
`src/h06rl_verify.py`, config `configs/h06_rl_task_scheduling_v1.json`,
`experiments/h06_rl_task_scheduling_v1/`,
`reports/H06_RL_TASK_SCHEDULING_V1.md`.
