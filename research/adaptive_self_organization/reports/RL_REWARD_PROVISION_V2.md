# 3-teacher RL reward-provision meta-optimization v2 — result report

Date: 2026-12-17 (Asia/Tokyo). Prereg: `../preregistration/RL_REWARD_PROVISION_V2.md`; experiment: `../experiments/rl_reward_provision_v2/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `RL_REWARD_PROVISION_V2_NOT_SUPPORTED`; REINFORCE/A2C/PPO all fail at least one frozen criterion vs FIXED_TIMES; REINFORCE/A2C beat greedy-probe; independent verifier PASS 6/6; new attempts15; cumulative ledger2,045.

Fresh data seed2026127200, model/policy seeds2026127201–7203. Three teachers `[0.5u²,0.5uv,0.5u³]`, width14 K1 A2 horizon6,10 blocks×200 updates=2,000 updates/model, batch32 lr0.001 CPU single thread. Action space all120 injective triples `(t0,t1,t2)` from6 times. Probe state `log1p(E_probe)` 3×6 + block fraction (19 dims); reward log reduction of `J=mean_k min_j E[k,j]`. RL policies train50 meta-episodes per seed, then deterministic greedy evaluation on held-out seed; final assignment validation-calibrated among120 and applied to test.

## Results (medians over3 seeds)

| Arm | Val pass | Test pass | Median final test mean NMSE | Median final val mean NMSE | Selected times by seed | Median CPU s |
|---|---:|---:|---:|---:|---|---:|
| FIXED_TIMES [1,3,5] | 3/3 | 3/3 | 0.00113544 | 0.00115782 | [1,3,5] all | 1.20 |
| GREEDY_PROBE | 1/3 | 1/3 | 0.02844459 | 0.02740505 | [5,0,3]/[1,2,4]/[5,3,1] | 1.20 |
| REINFORCE | 3/3 | 3/3 | 0.00123106 | 0.00134627 | [4,2,3]/[3,5,4]/[4,5,1] | 59.25 |
| A2C | 2/3 | 2/3 | **0.00078968** | **0.00084262** | [3,5,1]/[2,3,4]/[5,2,3] | 59.55 |
| PPO | 1/3 | 1/3 | 0.04831374 | 0.04653174 | [4,2,3]/[3,2,0]/[2,5,1] | 59.64 |

- Criteria require median test NMSE lower than FIXED and pass count≥FIXED3/3.
  - REINFORCE:3/3 pass but median .001231 > FIXED .001135 → fails fixed; beats greedy .028445 → NOT_SUPPORTED.
  - A2C:median .000790 < FIXED .001135 but pass2/3 <3 → fails fixed; beats greedy → NOT_SUPPORTED. Better solved-seed central NMSE but one seed failed gate .0465 (quality/reliability tradeoff).
  - PPO:1/3 at .048314, fails both fixed and greedy → NOT_SUPPORTED.
- Overall `RL_REWARD_PROVISION_V2_NOT_SUPPORTED`; arm verdicts `RL_REINFORCE_REWARD_OPT_NOT_SUPPORTED`, `RL_A2C_REWARD_OPT_NOT_SUPPORTED`, `RL_PPO_REWARD_OPT_NOT_SUPPORTED`.
- Scaling from v1 (2 teachers/30 actions where all RL arms beat baselines) to v2 (3 teachers/120 actions) removes clean RL superiority under frozen criteria: fixed [1,3,5] strong3/3, probe-greedy poor1/3; only A2C median lowers but one seed fails. Meta-RL cost~59–60s/run vs baselines~1.2s (50 episodes), no efficiency claim.
- Model params308 all arms; policy MLP19→32→32→120. Full per-seed/return logs in archive.

## Verification and artifacts

- Independent verifier `src/rlrp2_verify.py`: **PASS 6/6** (`experiments/rl_reward_provision_v2/verification.json`):8 pre-run text hashes+dataset SHA256 `15e2d92e1f9967a894378cc0b1261194268c4de9ea780bdf3de9b3e9ff81c1c9`; archive40 files/513,018 bytes full hashes(data1,records15,model checkpoints15,policy checkpoints9);15-run grid all `ok`; independent replay from initial W of every held-out episode checks fixed/greedy/RL argmax actions, performs2,000 updates with recorded actions/masked RNG, matches final checkpoints max diff0 and recomputes validation-calibrated test metrics max diff0; policy hashes, criteria, verdicts, ledger(15 new,prior2030,cumulative2045) recomputed.
- Code: `src/rlrp2_freeze.py`, `src/rlrp2_runner.py`, `src/rlrp2_archive_manifest.py`, `src/rlrp2_verify.py`, reused frozen`model_kernel_v1.py`; config `configs/rl_reward_provision_v2.json`; prereg `preregistration/RL_REWARD_PROVISION_V2.md`; experiment `experiments/rl_reward_provision_v2/`; external archive `~/ARC_Library/ARC_AOS_rl_reward_provision_v2`.
- Limits: synthetic three-teacher polynomial task, one width14 K1 A2,10 blocks×200 updates,120 assignments,50 meta-training episodes per RL seed,3 fresh seeds, CPU/NumPy ARC vs PyTorch policy, probe-state MDP only; no universal optimizer, large-scale ARC, language, circuit-sharing, theorem or final-target claim. Prior broad claims remain NOT_VERIFIED.
