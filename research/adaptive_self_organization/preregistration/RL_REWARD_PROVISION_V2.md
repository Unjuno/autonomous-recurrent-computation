# H10/R11 reward-provision reinforcement-learning meta-optimization v2 (3 teachers, 120 assignments) — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new experiment grid
**15 runs** (5 arms ×3 fresh seeds); prior cumulative ledger2,030 -> **2,045**
(no fixed cap).

## Scope and change from v1

v1 used two teachers (`[0.5u²,0.5uv]`) and30 injective teacher-to-time
assignments; REINFORCE/A2C/PPO policies beat fixed[1,3] and greedy-probe
medians with3/3 pass. This v2 extends the reward-provision MDP to **three
teachers** (`[0.5u²,0.5uv,0.5u³]`) with **all120 ordered injective
assignments** of3 teachers to horizon6 times, testing whether RL meta-policies
still improve over fixed[1,3,5] and greedy-probe baselines as combinatorial
action space grows from30→120. Same10 blocks×200 updates=2,000 updates per
model; policy meta-training50 episodes per seed. Synthetic reward-optimizer
pilot only, not broad ARC/language/circuit/theorem/final-target verification.

## Frozen task and data

- Fresh data seed `2026127200`; fresh model/policy seeds `2026127201..7203`.
- Raw uniform[-1,1]^2 train2048, probe512, validation512, test2048. Targets:
  `y0=0.5u²`, `y1=0.5uv`, `y2=0.5u³`. Dataset raw SHA256 in pre-run manifest.
- Width14 K1 A2 horizon6, batch32, Adam lr0.001, clip1.0, CPU single thread;
  c zeros, W orthogonal from seed. Active teacher loss via frozen
  `loss_grad(...,"A2",compute_grad_c=True)`.
- Cost matrix `E[k,j]=mean((pred_j-y_k)²)*invvar_k`; probe objective
  `J=mean_k min_j E[k,j]`; block reward
  `r_t=log((J_before+1e-6)/(J_after+1e-6))`. Action space all ordered
  injective triples `(t0,t1,t2)` with distinct times in0..5 =120 actions.
- Final validation-calibrated assignment among120 minimizing mean of3
  teacher NMSE; apply to test; pass iff all3 selected teacher validation/test
  NMSE<=gate0.01. Test never used for choices/reward/calibration.

## Frozen arms (5×3 fresh seeds=15 runs)

- `FIXED_TIMES`: assignment `(1,3,5)` every block; no RL.
- `GREEDY_PROBE`: each block choose assignment minimizing mean3-teacher probe
  cost (lexicographic tie); no RL.
- `REINFORCE`, `A2C`, `PPO`: meta-RL policy over120 assignments. State is
  flattened `log1p(E_probe)` (18 dims)+block fraction (1 dim)=19 dims. Policy
  MLP19→32 tanh→32 tanh→120 logits; critic head linear32→1 (A2C/PPO). For each
  RL replicate, train over50 meta-training episodes; episode e uses fresh ARC
  initial seed `model_seed+100000+e*101` and minibatch RNG seed
  `episode_seed+900000`; policy RNG deterministic from
  `torch.manual_seed(model_seed)`. Reward uses probe only.
  - REINFORCE: stochastic Categorical action, returns-to-go gamma0.95,
    moving-average baseline, entropy0.01, Adam policy lr0.003, clip1.
  - A2C: one-step contextual TD reward−V, gamma0.95 terminal next-value0,
    actor `-logp*td.detach()`, critic0.5×td², entropy0.01.
  - PPO: rollouts of5 episodes (50 transitions), returns gamma0.95,
    normalized return−V advantages,4 full-batch epochs, clip0.2, critic
    coef0.5, entropy0.01.
  Evaluate deterministic greedy policy on held-out episode seed=`model_seed`,
  minibatch RNG=`model_seed+900000`; save model/policy checkpoints.
- Baselines likewise train one held-out evaluation episode with ARC
  seed=`model_seed`, same blocks/updates/RNG formula. Test never used.

## Frozen criteria and verdicts

- Per arm medians over3 seeds: final test/validation mean NMSE, pass counts,
  selected times per seed.
- For each RL arm A: `beats_fixed` iff median test NMSE(A)<median(FIXED) AND A
  test pass count>=FIXED; `beats_greedy` iff median(A)<median(GREEDY) AND A
  pass count>=GREEDY. `arm_supported` iff both.
- Verdicts `RL_REINFORCE_REWARD_OPT_SUPPORTED`/`...NOT_SUPPORTED`,
  `RL_A2C...`, `RL_PPO...`; overall `RL_REWARD_PROVISION_V2_SUPPORTED` iff at
  least one RL arm supported, else `RL_REWARD_PROVISION_V2_NOT_SUPPORTED`.
  Report all medians/pass counts, selected times, policy returns/curves,
  limitations; no threshold changes after outcomes.

## Limits

Synthetic three-teacher polynomial task, one width14 K1 A2,10 blocks×200
updates=2,000 updates/model,120 discrete assignments,50 meta-training episodes
per RL seed,3 fresh seeds, CPU/NumPy ARC vs PyTorch policy, probe-state MDP
only; no universal optimizer, large-scale ARC, language, circuit-sharing,
theorem or final-target claim. Prior broad claims remain NOT_VERIFIED.

## Artifacts

`src/rlrp2_freeze.py`, `src/rlrp2_runner.py`, `src/rlrp2_archive_manifest.py`,
`src/rlrp2_verify.py`, config `configs/rl_reward_provision_v2.json`,
`experiments/rl_reward_provision_v2/`, `reports/RL_REWARD_PROVISION_V2.md`.
