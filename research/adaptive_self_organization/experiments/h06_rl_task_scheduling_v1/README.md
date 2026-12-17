# H06/R05 reinforcement-learning task scheduling for shared-circuit interference mitigation v1

Status: **COMPLETE — overall `H06_RL_TASK_SCHEDULING_SUPPORTED` (narrow, driven by REINFORCE only); REINFORCE beats JOINT and ALTERNATE medians with equal task-pass count; A2C/PPO collapse to constant JOINT policy and do not beat JOINT; independent verifier PASS 6/6.** New learning attempts **15** (5 arms×3 fresh seeds); cumulative ledger **2,060** under user-authorized no-fixed-cap phase.

Fresh data seed2026127300, model/policy seeds2026127301–7303. Two tasks share quadratic basis `b(u,v)=[0.5u²,0.5v²,0.5uv]` with mixers M1/M2; raw uniform[-1,1]^2 train2048/probe512/validation512/test2048. One shared ARC model W,c width14 K1 A2 horizon6, active times[1,3,5], task-channel input, batch32 lr0.001 CPU single thread; shared params308 vs duplicated pair616. Ten decision blocks×200 updates=2,000 updates/episode; actions: 0=train taskA, 1=train taskB, 2=joint average gradient both tasks. Probe state6 dims `[log1p(J_A),log1p(J_B),block_fraction,prev_action_onehot3]`; reward log reduction of combined probe objective `0.5*(J_A+J_B)`. RL arms train50 meta-episodes per seed then greedy evaluation on held-out seed; baselines train one held-out episode. Test never used for choices/reward.

## Results (medians over3 seeds)

| Arm | Task val pass (/6) | Task test pass (/6) | Median combined test mean NMSE | Median combined val mean NMSE | Median taskA test mean | Median taskB test mean | Median CPU s | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| JOINT | 3 | 3 | 0.00703896 | 0.00691600 | 0.00660939 | 0.00746853 | 2.27 | baseline |
| ALTERNATE | 1 | 1 | 0.11561837 | 0.11708329 | 0.21986304 | 0.01137370 | 1.22 | baseline |
| REINFORCE | 3 | 3 | **0.00587127** | **0.00548543** | 0.00608978 | 0.00565275 | 86.05 | **SUPPORTED** |
| A2C | 3 | 3 | 0.00703896 | 0.00691600 | 0.00660939 | 0.00746853 | 109.11 | NOT_SUPPORTED |
| PPO | 3 | 3 | 0.00703896 | 0.00691600 | 0.00660939 | 0.00746853 | 97.36 | NOT_SUPPORTED |

- Frozen criteria: beats JOINT iff task test pass count≥JOINT(3/6) and median combined NMSE<JOINT; beats ALTERNATE analogously (3/6 and<.1156). REINFORCE has pass3/6 and median .005871<.007039 JOINT and<.115618 ALTERNATE → `H06_RL_REINFORCE_SCHEDULING_SUPPORTED`; A2C/PPO have equal matrix metrics to JOINT (not strict lower) → `H06_RL_A2C_SCHEDULING_NOT_SUPPORTED`, `H06_RL_PPO_SCHEDULING_NOT_SUPPORTED`; overall **`H06_RL_TASK_SCHEDULING_SUPPORTED`**.
- Magnitude nuance: REINFORCE median combined test .005871 vs JOINT .007039 is ~16.6% lower, but both pass only3/6 task tests overall (one seed passes2/2, one1/2, one0/2). Absolute improvement is modest and task-specific: taskA median .00609 vs .00661, taskB .00565 vs .00747. Not a broad circuit-sharing breakthrough.
- Deterministic greedy schedules: JOINT all[2,...]; ALTERNATE [0,1,...]; A2C/PPO all converge to all[2,...] (identical to JOINT). REINFORCE: seed7301 all[2,...] (same as JOINT); seed7302 [1,2,2,...] (one taskB warmup then joint); seed7303 [0,2,1,2,1,2,1,2,1,2] (alternating A/B then joint). Improvements on seeds7302/7303 come from early non-joint blocks; seed7301 unchanged.
- ALTERNATE severe failure median .1156, taskA .2199 (alternating single-task steps destabilize shared A outputs). RL policies avoid pure alternation long-term; A2C/PPO learn immediate/near-constant joint policy, REINFORCE explores brief warm-up/alternation then settles mostly joint.
- CPU: JOINT2.27s, ALTERNATE1.22s; RL86–109s including50 meta-episodes+eval. No wall-clock efficiency claim.
- Model params308 all arms; policy MLP6→32→32→3.

## Verification and limits

Independent verifier `h06rl_verify.py`: **PASS 6/6**. Pre-run manifest8 text files + dataset SHA256 `cd9f57dbdb57668696cbdf8ca218ca50adafef882f58a8a921d2737e0f19811c`; archive40 files /484,129 bytes full-hash checked (data1, records15, model checkpoints15, policy checkpoints9); 15-run grid all `ok`; independent replay of every held-out evaluation episode from initial W/c, checks JOINT/ALTERNATE/RL argmax actions every block, executes2,000 updates with recorded actions/masked RNG, matches final checkpoints max diff0 and recomputes combined/per-task metrics max diff0; policy hashes, criteria/verdicts/ledger(15 new, prior2045, cumulative2060) recomputed. Limits: synthetic two-task quadratic-basis, one width14 K1 A2 shared model308 params,10 blocks×200 updates,3-action scheduling MDP,50 meta-episodes per RL seed,3 fresh seeds, CPU/NumPy ARC vs PyTorch policy, probe-state MDP only; no explicit build/transport/movement economics, contention, arbitrary task families, biological validation or broad H06/R05/final-target claim.
