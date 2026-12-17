# H10/R11 reward-provision reinforcement-learning meta-optimization v1 — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered study under the user's explicit 2026-12-17 authorization: no
learning budget was presented, local PC may be used freely, so the prior
self-imposed 2,000-run cap is superseded and no fixed cap is imposed for this
new phase. Bounded new experiment grid **15 runs** (5 arms ×3 fresh seeds);
prior cumulative learning attempts 2,000 -> **2,015** (no fixed cap; ledger
continues counting).

## Scope

The project's reward optimizer chooses teachers/internal output times for the
fixed ARC kernel; prior deterministic greedy/candidate rules are not solved
outer optimization. This study tests whether reinforcement-learning
meta-policies over teacher-to-time assignments improve final task learning
over strong fixed/greedy baselines. Task: 2 teachers `[0.5u², 0.5uv]` from
`(u,v)~Uniform[-1,1]^2`, width14 K1 A2 adaptive kernel horizon6, 10 decision
blocks ×200 updates =2,000 updates per training episode. Actions are all30
ordered injective teacher-to-time assignments `(t0,t1)`, `0<=t0!=t1<=5`. At
each block the controller observes the 2×6 normalized probe cost matrix (and
block index) and chooses an assignment used for the next200 updates; reward is
the log reduction in probe objective `mean_k min_j E[k,j]` over the block.
Final model quality is evaluated at a validation-calibrated assignment
(chosen among30 to minimize validation assignment mean NMSE, then applied
unchanged to test). This is a bounded synthetic reward-optimization study, not
a language/circuit-sharing/theorem/final-target verification.

## Frozen task and data

- Fresh data seed `2026127000`; fresh model/policy seeds `2026127001..7003`.
- Raw uniform[-1,1]^2 splits: train2048, probe512 (state/reward only),
  validation512 (final assignment calibration), test2048 (final only).
  Targets at teacher k: `y0=0.5u²`, `y1=0.5uv`. Raw dataset SHA256 in pre-run
  manifest.
- Kernel: `model_kernel_v1` width14 K1 A2, horizon6, batch32, Adam lr0.001,
  global gradient-norm clip1.0, CPU single thread; c initialized zeros and W
  orthogonal from seed as in prior H15 studies. Training loss on chosen
  action times is mean normalized MSE over the two active teachers via frozen
  `loss_grad(...,"A2",compute_grad_c=True)`; adaptive Adam state resets each
  training episode.
- Probe/validation/test cost matrix `E[k,j]=mean((pred_j-y_k)²)*invvar_k`,
  `invvar_k=1/var(train target k)`. Probe objective
  `J=mean_k min_j E[k,j]`. Block reward
  `r_t=log((J_before+1e-6)/(J_after+1e-6))`.
- Final calibration: enumerate all30 assignments, pick
  `a*=argmin mean_k E_val[k,a_k]` (lexicographic tie by fixed action order);
  report `final_val_mean=mean_k E_val[k,a*_k]`,
  `final_test_mean=mean_k E_test[k,a*_k]`, and pass iff all selected
  per-teacher validation/test NMSE<=gate0.01. Test never used for policy
  choices, reward or calibration.

## Frozen arms (5×3 fresh seeds=15 runs)

- `FIXED_TIMES`: assignment `(1,3)` at every block; no RL.
- `GREEDY_PROBE`: at each block choose assignment minimizing
  `mean_k E_probe[k,a_k]` on current probe cost matrix (lexicographic tie);
  no RL.
- `REINFORCE`, `A2C`, `PPO`: meta-RL policy over the30 assignments. State is
  flattened `log1p(E_probe)` (12 dims) plus block index/(blocks-1) (1 dim).
  Policy MLP: 13→32 tanh→32 tanh→30 logits; critic head (for A2C/PPO) linear
 32→1; torch seed=model seed. For each RL replicate, train policy over
  **50 meta-training episodes**; episode e uses fresh ARC initial seed
  `model_seed+100000+e*101` and fresh minibatch RNG seed
  `episode_seed+900000`, while policy RNG state advances deterministically from
  `torch.manual_seed(model_seed)`. Reward uses probe only.
  - REINFORCE: stochastic Categorical actions, returns-to-go gamma0.95,
    moving-average return baseline, actor+entropy loss, Adam policy lr0.003,
    entropy coef0.01, gradient clip1.
  - A2C: stochastic episode, one-step TD target with gamma0.95 and terminal
    next-value0, actor `-logp*td.detach()`, critic0.5×td², entropy0.01, Adam
    lr0.003, clip1.
  - PPO: rollouts of5 episodes (50 transitions), returns-to-go gamma0.95,
    advantages return−V, normalize advantages, 4 epochs full-batch clipped
    objective epsilon0.2, critic coef0.5, entropy0.01, Adam lr0.003, clip1.
  After meta-training, evaluate the deterministic greedy policy (argmax logits)
  on a held-out evaluation episode using ARC seed=`model_seed`, blocks10,
  minibatch RNG seed=`model_seed+900000`; save model and policy checkpoints.
- Baselines likewise train one held-out evaluation episode with ARC
  seed=`model_seed`, same blocks/updates/minibatch RNG formula. RL evaluation
  never grades on a meta-training episode seed.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: median final test mean NMSE, median final
  validation mean NMSE, final test/val pass counts, selected times per seed.
- For any RL arm `A` in {REINFORCE,A2C,PPO}:
  `beats_fixed` true iff median(final_test_mean A) <
  median(final_test_mean FIXED_TIMES) AND A final test pass count >=
  FIXED_TIMES pass count; `beats_greedy` true iff median(A) <
  median(GREEDY_PROBE) AND A pass count >= GREEDY_PROBE pass count.
  `arm_supported` true iff both.
- Verdicts: `RL_REINFORCE_REWARD_OPT_SUPPORTED`/`...NOT_SUPPORTED`,
  `RL_A2C_REWARD_OPT_SUPPORTED`/`...NOT_SUPPORTED`,
  `RL_PPO_REWARD_OPT_SUPPORTED`/`...NOT_SUPPORTED`; overall
  `RL_REWARD_PROVISION_SUPPORTED` iff at least one RL arm is supported, else
  `RL_REWARD_PROVISION_NOT_SUPPORTED`. Report all medians/pass counts,
  baseline selection behavior, policy return curves and limitations; no
  threshold changes after outcomes.

## Limits

Synthetic two-teacher quadratic probe task, one width14 K1 A2, 10 blocks×200
updates=2,000 updates per model, 30 discrete assignments, 50 meta-training
episodes per RL seed, 3 fresh seeds, CPU/NumPy ARC vs PyTorch policy, only
probe-state MDP; no universal reward-optimizer, large-scale ARC, language,
circuit-sharing, theorem or final-target claim.

## Artifacts

`src/rlrp_freeze.py`, `src/rlrp_runner.py`, `src/rlrp_archive_manifest.py`,
`src/rlrp_verify.py`, config `configs/rl_reward_provision_v1.json`,
`experiments/rl_reward_provision_v1/`, `reports/RL_REWARD_PROVISION_V1.md`.
