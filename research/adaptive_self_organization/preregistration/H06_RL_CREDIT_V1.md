# H06/R05 RL credit-assignment and replay-allocation study v1 — preregistration

Status: fixed before training. Date 2026-12-20 Asia/Tokyo. New separately
preregistered bounded study under the user-authorized no-fixed-cap phase (local
PC free; prior self-imposed 2,000-run cap superseded). Bounded new learning
attempts **30** (10 arms x 3 fresh seeds); prior cumulative ledger 3,403 ->
**3,433** (no fixed cap).

## Scope and motivation

Prior `h06_rl_replay_scheduling_v1` showed that old-task replay restores
retention gates in a three-task cumulative proxy, but REINFORCE/A2C/PPO all
collapsed to high replay and tied fixed strong replay. This v1 isolates the
credit-assignment and policy-optimization question on the same kind of
three-task replay-allocation MDP with denser decision blocks, an explicit
2:1 / 4:1 replay action set, fixed replay controls, potential-based reward
shaping vs terminal-only reward, GAE(lambda=.95), PPO clipping, a KL anchor to
the initial policy, and best-of-3 policy selection. Synthetic proxy only; no
full circuit-level, language/KV-cache/scaled-architecture, biological or broad
H06/R05/H08/R07/R12/final-target claim.

## Frozen task, model, data

- Fresh data seed `2026134900`; fresh model/policy seeds `2026134901..4903`.
  Raw uniform[-1,1]^2 split train 2048, probe 512, validation 512, test 2048.
  Shared basis `b=[.5u^2,.5v^2,.5uv]`; fixed fresh mixers
  TaskA `[[0.9,0.25,-0.15],[-0.15,1.0,0.3],[0.2,-0.2,0.95]]`,
  TaskB `[[1.0,-0.25,0.2],[0.35,0.9,0.15],[-0.1,0.25,1.05]]`,
  TaskC `[[0.85,0.3,0.25],[-0.2,0.95,-0.35],[0.15,0.2,1.0]]`; targets `b@M`
  at active times `[1,3,5]` (the 2nd/4th/6th readout steps of horizon 6).
  Dataset raw SHA256 is recorded in the pre-run manifest.
- One shared ARC model `(W,c)` width 14, K1 A2 horizon 6, task-channel input
  `x[:,2+task_id]=0.5` (A=0,B=1,C=2), fixed readout, params W196+C112=308,
  analytic MAC 1176/example. Adam lr 0.001, batch 32, clip 1.0, gate = all
  three output NMSE <= 0.01 per task, CPU single thread per run (9 parallel
  workers; per-run CPU timing).
- Training protocol: Phase 1 TaskA **3,000 updates** with no controller.
  Phase 2 (train TaskB, old pool `[A]`) and Phase 3 (train TaskC, old pool
  `[A,B]`) each have **10 blocks x 250 updates = 2,500 updates**; total
  updates per evaluation episode 3,000 + 2 x 2,500 = 8,000; Adam state kept.
  In every update of stages 2/3 the controller chooses replay count
  `r in {0,1,2,4}`; each update draws one current-task minibatch and `r`
  replay minibatches round-robin over the old pool, then applies the average
  gradient `(g_current + sum g_replay)/(1+r)`.
- Probe state is 9-dim `[log1p(qA),log1p(qB),log1p(qC),stage(0/1),
  block/blocks, prev_action_onehot(4)]` on the probe split. The scalar
  objective throughout stages 2/3 is `J=(qA+qB+qC)/3`; potential
  `Phi(s) = -log(J + 1e-6)`. Dense reward is potential-based shaping
  `F_t = shaping_gamma*Phi(s_{t+1}) - Phi(s_t)` with shaping_gamma 0.95.
  Terminal-only reward is 0 on blocks 0..18 and on the final block equals
  `log((J_at_stage2_start + 1e-6)/(J_final + 1e-6))` (the total log reduction).
- Policy MLP 9->32->32->(4 logits + 1 value), Tanh hidden, Xavier init, Adam
  lr 0.003, entropy coef 0.01, gamma 0.95, GAE lambda 0.95; 50 meta-training
  episodes per seed/candidate. Episode e uses fresh ARC init seed
  `meta_seed=seed+100000+e*101` and minibatch RNG `meta_seed+900000`; policy
  RNG deterministic from `torch.manual_seed(seed)`. Greedy deterministic
  evaluation on fresh init seed `seed`, RNG `seed+900000`.

## Frozen arms (10 x 3 fresh seeds = 30 runs)

- Fixed controls (no policy, one evaluation episode): `FIXED_R0` (r=0),
  `FIXED_R1` (r=1), `FIXED_R2` (r=2, 2:1 old:current), `FIXED_R4` (r=4).
- `REINFORCE_TERMINAL`: stochastic Categorical actions; terminal-only reward
  at the final transition; discounted returns-to-go gamma 0.95; moving
  average baseline 0.9/0.1; shared+actor params only; entropy 0.01.
- `REINFORCE_SHAPED`: same as above with dense potential-based shaping reward
  per block.
- `A2C_GAE95`: actor-critic on dense shaping reward; critic value head;
  per-episode GAE(lambda=.95); one policy/critic step per episode;
  actor `-logp*advantage`, critic 0.5*(V-return)^2, entropy 0.01.
- `PPO_GAE95`: PPO with GAE(lambda=.95); rollout buffer of 5 episodes (100
  transitions), per-episode GAE at buffer flush, normalized advantages,
  4 full-batch epochs, clip 0.2, critic coef 0.5, entropy 0.01, grad clip 1.
- `PPO_GAE95_KL`: same PPO plus an analytic categorical KL penalty to a
  frozen copy of the initial policy; coefficient annealed linearly from 1.0
  to 0.1 over the 10 PPO updates.
- `PPO_GAE95_BEST3`: train 3 independent PPO_GAE95 policy candidates with
  seeds `seed + 1,000,000*b` for b=0,1,2; select the candidate with the
  highest mean return over its last 10 meta-training episodes; evaluate the
  selected policy greedily and save only that policy checkpoint.
- Test data are never used for policy choices, rewards, shaping or selection.

## Frozen criteria and verdicts

- Summary per arm over 3 seeds: A/B/C test pass counts, total task test pass
  count (max 9), all-three pass count (max 3), median A/B/C test means,
  median combined test mean (mean of three task means), action sequences,
  episode returns, last-10 training return, params/MAC, CPU.
- Fixed support: for `FIXED_R1`, `FIXED_R2`, `FIXED_R4`, fixed_arm_supported
  iff retention_improved vs FIXED_R0 (A and B medians lower and A/B pass
  counts >=) AND acquisition_preserved vs FIXED_R0 (C median <= and C pass
  count >=); FIXED_R0 is the no-replay reference.
- For each RL arm A: `beats_all_fixed` iff for every fixed arm F in
  {FIXED_R0,FIXED_R1,FIXED_R2,FIXED_R4} the total task test pass count of A
  is >= F and the median combined test mean of A is < F; plus
  `retention_improved` and `acquisition_preserved` vs FIXED_R0 as defined
  above. `arm_supported` iff all three hold. Per-arm verdict
  `H06_RL_{ARM}_CREDIT_SUPPORTED` if supported else `..._NOT_SUPPORTED`.
- Secondary frozen credit-assignment contrasts (each: first arm's total task
  test pass count >= second's AND median combined test mean < second's):
  `shaping_vs_terminal` (REINFORCE_SHAPED vs REINFORCE_TERMINAL),
  `gae_vs_shaping` (A2C_GAE95 vs REINFORCE_SHAPED),
  `ppo_vs_a2c` (PPO_GAE95 vs A2C_GAE95),
  `kl_vs_ppo` (PPO_GAE95_KL vs PPO_GAE95),
  `best3_vs_ppo` (PPO_GAE95_BEST3 vs PPO_GAE95). Verdicts
  `H06_CREDIT_{CONTRAST}_SUPPORTED`/`_NOT_SUPPORTED`.
- Overall `H06_RL_CREDIT_V1_SUPPORTED` iff at least one RL arm is supported,
  else `H06_RL_CREDIT_V1_NOT_SUPPORTED`. Report all medians, pass counts,
  schedules, returns and CPU; no threshold changes after outcomes.

## Limits

Synthetic three-task shared-basis quadratic proxy, one width-14 K1 A2 model of
308 params, 8,000 updates/episode, replay counts {0,1,2,4}, 50 meta-episodes
per RL seed/candidate, 3 fresh seeds, CPU/NumPy ARC vs PyTorch policy (9
parallel workers; per-run CPU timing), probe-state MDP; fixed replay is a
strong null and RL meta-training costs extra CPU; verifier replays evaluation
episodes, diagnostics and analysis from checkpoints/policy and does not
re-run meta-training trajectories; stored-data replay assumed free (no
memory/transport economics); single-neuron ablation proxy only; no full
circuit equivalence/cumulative-capability proof, unknown primitives,
language/KV-cache/scaled architecture, biological validation or broad
H06/R05/H08/R07/R12/final-target claim.

## Artifacts

`src/h06rlc_freeze.py`, `src/h06rlc_runner.py`,
`src/h06rlc_archive_manifest.py`, `src/h06rlc_verify.py`,
config `configs/h06_rl_credit_v1.json`,
`experiments/h06_rl_credit_v1/`, `reports/H06_RL_CREDIT_V1.md`.
