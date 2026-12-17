# H06/R05 RL task scheduling for shared-circuit interference mitigation v1 — result report

Date: 2026-12-17 (Asia/Tokyo). Prereg: `../preregistration/H06_RL_TASK_SCHEDULING_V1.md`; experiment: `../experiments/h06_rl_task_scheduling_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall `H06_RL_TASK_SCHEDULING_SUPPORTED` (narrow, driven solely by REINFORCE); `H06_RL_REINFORCE_SCHEDULING_SUPPORTED`, `H06_RL_A2C_SCHEDULING_NOT_SUPPORTED`, `H06_RL_PPO_SCHEDULING_NOT_SUPPORTED`; independent verifier PASS 6/6; new attempts15; cumulative ledger2,060.

Fresh data seed2026127300, model/policy seeds2026127301–7303. Two tasks share quadratic basis `[0.5u²,0.5v²,0.5uv]` with mixers M1/M2; train2048/probe512/validation512/test2048. Shared ARC model width14 K1 A2 horizon6 active[1,3,5], task-channel input, batch32 lr0.001 CPU single thread; params308 vs duplicated pair616. Ten blocks×200 updates=2,000 updates/episode; actions0=trainA,1=trainB,2=joint average gradient both. Probe state6 dims `[log1p(J_A),log1p(J_B),block_fraction,prev_action_onehot3]`; reward log reduction of `0.5*(J_A+J_B)`. RL trains50 meta-episodes per seed then greedy evaluation on held-out seed; baselines train one held-out episode.

## Results (medians over3 seeds)

| Arm | Val task pass | Test task pass (/6) | Median combined test mean NMSE | Median combined val mean NMSE | TaskA test mean | TaskB test mean | CPU s | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| JOINT | 3 | 3 | 0.00703896 | 0.00691600 | 0.00660939 | 0.00746853 | 2.27 | baseline |
| ALTERNATE | 1 | 1 | 0.11561837 | 0.11708329 | 0.21986304 | 0.01137370 | 1.22 | baseline |
| REINFORCE | 3 | 3 | **0.00587127** | **0.00548543** | 0.00608978 | 0.00565275 | 86.05 | **SUPPORTED** |
| A2C | 3 | 3 | 0.00703896 | 0.00691600 | 0.00660939 | 0.00746853 | 109.11 | NOT_SUPPORTED |
| PPO | 3 | 3 | 0.00703896 | 0.00691600 | 0.00660939 | 0.00746853 | 97.36 | NOT_SUPPORTED |

- Frozen criteria: beats JOINT iff test task pass count≥3/6 and median combined NMSE<.007039; beats ALTERNATE analogously (<.115618). REINFORCE satisfies both → supported; A2C/PPO exactly equal JOINT metrics (not strict lower) → not supported; overall `H06_RL_TASK_SCHEDULING_SUPPORTED` due REINFORCE.
- **Magnitude/reliability caveat:** REINFORCE median improvement over JOINT is ~16.6% (.005871 vs .007039), both pass only3/6 tasks across3 seeds (one seed2/2, one1/2, one0/2). TaskA .00609 vs .00661, taskB .00565 vs .00747. Narrow proxy positive, not broad circuit-sharing.
- Schedules: JOINT all[2,...]; ALTERNATE [0,1,...]; A2C and PPO greedy policies collapse to all joint action2 identical to JOINT; REINFORCE seed7301 all joint, seed7302 `[1,2,2,...]` (single taskB warm-up then joint), seed7303 `[0,2,1,2,1,2,1,2,1,2]` (early A/B alternation then joint). Thus gains arise from brief early non-joint blocks on2/3 seeds; seed7301 unchanged.
- ALTERNATE fails badly (median .1156; taskA .2199), confirming task-switching interference in this protocol. RL policies avoid sustained alternation, mostly converging to joint training.
- CPU JOINT2.27s/ALTERNATE1.22s vs RL86–109s (50 meta-episodes+eval). No efficiency claim. Params308 all arms; policy MLP6→32→32→3.

## Verification and artifacts

- Independent verifier `src/h06rl_verify.py`: **PASS 6/6** (`experiments/h06_rl_task_scheduling_v1/verification.json`):8 pre-run text hashes+dataset SHA256 `cd9f57dbdb57668696cbdf8ca218ca50adafef882f58a8a921d2737e0f19811c`; archive40 files/484,129 bytes full hashes(data1,records15,model checkpoints15,policy checkpoints9);15-run grid all `ok`; replay every held-out eval episode from initial W/c, checks JOINT/ALTERNATE/RL argmax actions, executes2,000 updates with recorded schedules/masked RNG, matches final checkpoints max diff0 and recomputes metrics max diff0; policy hashes, criteria/verdicts/ledger(15 new,prior2045,cumulative2060) recomputed.
- Code: `src/h06rl_freeze.py`, `src/h06rl_runner.py`, `src/h06rl_archive_manifest.py`, `src/h06rl_verify.py`, reused frozen`model_kernel_v1.py`; config `configs/h06_rl_task_scheduling_v1.json`; prereg `preregistration/H06_RL_TASK_SCHEDULING_V1.md`; experiment `experiments/h06_rl_task_scheduling_v1/`; external archive `~/ARC_Library/ARC_AOS_h06_rl_task_scheduling_v1`.
- Limits: synthetic two-task quadratic-basis, one width14 K1 A2 shared model308 params,10 blocks×200 updates,3-action scheduling MDP,50 meta-episodes per RL seed,3 fresh seeds, CPU/NumPy ARC vs PyTorch policy, probe-state MDP only; no explicit build/transport/movement economics, contention, arbitrary task families, biological validation or broad H06/R05/final-target claim. Prior broad claims remain NOT_VERIFIED.
