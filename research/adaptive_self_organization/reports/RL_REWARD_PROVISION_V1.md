# Reinforcement-learning reward-provision meta-optimization v1 — result report

Date: 2026-12-17 (Asia/Tokyo). Prereg: `../preregistration/RL_REWARD_PROVISION_V1.md`; experiment: `../experiments/rl_reward_provision_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `RL_REWARD_PROVISION_SUPPORTED` (narrow synthetic proxy): REINFORCE, A2C and PPO all beat FIXED_TIMES and GREEDY_PROBE median final test NMSE with 3/3 test passes. Independent verifier PASS 6/6; new attempts15; cumulative ledger2,015 under explicit user-authorized no-fixed-cap phase (2026-12-17).

User stated no learning budget was presented and local PC may be used freely; prior self-imposed2,000-run cap is superseded for this phase. Task: 2 teachers `[0.5u²,0.5uv]`, width14 K1 A2 horizon6, 10 decision blocks×200 updates=2,000 updates per episode, batch32 lr0.001 CPU single thread; action space30 injective teacher-to-time assignments `(t0,t1)`; probe state flattened `log1p(E_probe)` (2×6)+block fraction; block reward `log((J_before+1e-6)/(J_after+1e-6))`, `J=mean_k min_j E[k,j]`. Final evaluation calibration chooses assignment minimizing validation mean NMSE, then applies unchanged to test.

## Arms and results (medians over3 seeds)

| Arm | Val pass | Test pass | Median final test mean NMSE | Median final val mean NMSE | Selected times by seed | Median CPU s |
|---|---:|---:|---:|---:|---|---:|
| FIXED_TIMES [1,3] | 3/3 | 3/3 | 0.00082143 | 0.00070236 | [1,3]/[1,3]/[1,3] | 1.17 |
| GREEDY_PROBE | 0/3 | 0/3 | 0.30229055 | 0.30968358 | [5,0]/[2,0]/[5,0] | 1.09 |
| REINFORCE | 3/3 | 3/3 | **0.00018409** | 0.00014842 | [5,4]/[3,4]/[4,3] | 59.36 |
| A2C | 3/3 | 3/3 | 0.00019412 | 0.00016675 | [5,4]/[4,3]/[4,5] | 58.72 |
| PPO | 3/3 | 3/3 | 0.00032082 | 0.00025116 | [4,3]/[4,3]/[5,3] | 57.81 |

- Frozen criteria: all three RL arms have lower median test NMSE than FIXED and GREEDY and equal-or-better test pass count (3/3 vs3/3 and0/3) → `RL_REINFORCE_REWARD_OPT_SUPPORTED`, `RL_A2C_REWARD_OPT_SUPPORTED`, `RL_PPO_REWARD_OPT_SUPPORTED`, overall `RL_REWARD_PROVISION_SUPPORTED`.
- Relative to FIXED, RL medians are4.46×/4.23×/2.56× lower for REINFORCE/A2C/PPO. GREEDY_PROBE performs poorly (~368× worse than fixed,0/3 pass) because probe-greedy assignments oscillate; RL deterministic policies converge to constant late-time assignments per held-out evaluation episode (REINFORCE29=[5,4],18=[3,4],23=[4,3]; A2C29=[5,4],23=[4,3],24=[4,5]; PPO23=[4,3],23=[4,3],28=[5,3]). These late-time outputs beat fixed early [1,3] after validation calibration.
- Meta-training episode returns (50 episodes per RL seed): A2C median improved early10 4.66→late10 6.74 but late range0.18–9.37; REINFORCE/PPO returns were noisy (early→late4.70→4.11,4.75→4.63) despite good greedy evaluation. Full curves in archive records.
- Compute: baseline runs ~1.1s one2,000-update episode; RL runs~58–59s including50 meta-training episodes plus held-out evaluation. Fixed baseline already passes gate; this is relative reward-optimization evidence, not proof RL is necessary nor resource-efficiency claim.
- **Preserved failure:** v1 runner completed6 baseline records then crashed on first RL eval due inner selector `policy` shadowing outer policy (`attempt1_runner_error.txt`); frozen v1 unchanged. `rlrp_runner_v2.py` fixed capture naming, reused6 records, completed9 RL runs; unique total15.

## Verification and artifacts

- Independent verifier `src/rlrp_verify.py`: **PASS 6/6** (`experiments/rl_reward_provision_v1/verification.json`): 8 pre-run text hashes + dataset SHA256 `851bc8a77bc5ff16870d241ae97f1619c9d6dd64412325b408ba627aafb24492`; archive40 files/357,970 bytes full hashes (data1, records15, model checkpoints15, policy checkpoints9);15-run grid all `ok`; verifier replays each held-out evaluation episode from orthogonal initial W, checks fixed/greedy or RL policy argmax actions every block, performs all2,000 updates with recorded actions/masked RNG, matches final checkpoints max diff0 and recomputes validation-calibrated test metrics max diff0; policy checkpoint hashes, criteria/verdicts/ledger(15 new, prior2000, cumulative2015) recomputed.
- Code: `src/rlrp_freeze.py`, `src/rlrp_runner.py`, `src/rlrp_runner_v2.py`, `src/rlrp_archive_manifest.py`, `src/rlrp_verify.py`, reused frozen `src/model_kernel_v1.py`; config `configs/rl_reward_provision_v1.json`; prereg `preregistration/RL_REWARD_PROVISION_V1.md`; experiment `experiments/rl_reward_provision_v1/`; external archive `~/ARC_Library/ARC_AOS_rl_reward_provision_v1`.
- Limits: synthetic two-teacher quadratic probe task, one width14 K1 A2,2,000 updates per model,30 assignments,50 meta-training episodes per RL seed,3 fresh seeds, CPU/NumPy ARC vs PyTorch policy, probe-state MDP; no universal reward-optimizer, large-scale ARC, language, circuit-sharing, theorem or final-target claim. Prior broad claims remain NOT_VERIFIED.
