# H06/R05 RL credit-assignment and replay-allocation v1 — result report

Date: 2026-12-20 (Asia/Tokyo). Prereg: `../preregistration/H06_RL_CREDIT_V1.md`; experiment: `../experiments/h06_rl_credit_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H06_RL_CREDIT_V1_NOT_SUPPORTED`**; all six RL arms `..._CREDIT_NOT_SUPPORTED` under the frozen criteria, and all five credit contrasts NOT_SUPPORTED. `PPO_GAE95_KL` was the only RL arm that beat all four fixed replay controls on combined median. Independent verifier v3 PASS 6/6 with full evaluation replay max diff 0; 30 new attempts; cumulative ledger 3,433.

Fresh data seed `2026134900`, model/policy seeds `2026134901..4903`. Split train2048/probe512/val512/test2048; shared basis `b=[.5u^2,.5v^2,.5uv]` with fixed TaskA/B/C mixers; ARC width14 K1 A2 horizon6 task-channel input, fixed readout, params308, MAC1176; batch32, lr.001, clip1, gate all3 outputs<=.01 per task. Phase1 A 3,000 updates; stages B (old [A]) and C (old [A,B]) 10 blocks x 250 updates each; controller picks `r in {0,1,2,4}` per block; averaged gradient `(g_current+sum g_replay)/(1+r)`. Fixed arms r0/r1/r2/r4; RL arms terminal/shaped REINFORCE, A2C+GAE(.95), PPO+GAE(.95), PPO+KL anchor, PPO best-of-3 (50 meta-episodes each). 30 runs all ok.

## Results (medians over 3 seeds)

| Arm | A pass | B pass | C pass | Total (/9) | All-3 (/3) | Combined |
|---|---:|---:|---:|---:|---:|---:|
| FIXED_R0 | 0/3 | 0/3 | 3/3 | 3 | 0 | 1.15823 |
| FIXED_R1 | 3/3 | 0/3 | 3/3 | 6 | 0 | 0.53293 |
| FIXED_R2 | 2/3 | 2/3 | 2/3 | 6 | 2 | 0.0021642 |
| FIXED_R4 | 3/3 | 2/3 | 2/3 | **7** | 2 | 0.0024610 |
| REINFORCE_TERMINAL | 3/3 | 2/3 | 2/3 | **7** | 2 | 0.0024610 |
| REINFORCE_SHAPED | 2/3 | 2/3 | 2/3 | **7** | 2 | 0.0026204 |
| A2C_GAE95 | 2/3 | 2/3 | 2/3 | 6 | 2 | 0.0021407 |
| PPO_GAE95 | 2/3 | 2/3 | 2/3 | 6 | 2 | 0.0021407 |
| PPO_GAE95_KL | 2/3 | 2/3 | **3/3** | **7** | 2 | 0.0021411 |
| PPO_GAE95_BEST3 | 2/3 | 2/3 | 2/3 | 6 | 2 | 0.0026204 |

- **Criteria:** retention_improved true all RL arms; acquisition_preserved false all (C median .00206-.00332 > no-replay .000592); beats_all_fixed true only for PPO_GAE95_KL; arm_supported false all -> NOT_SUPPORTED. Fixed R2/R4 also fail acquisition -> `H06_FIXED_R2/R4_NOT_SUPPORTED`.
- **Credit contrasts:** shaping_vs_terminal, gae_vs_shaping, ppo_vs_a2c, kl_vs_ppo, best3_vs_ppo all NOT_SUPPORTED by the frozen (pass count >=, median strictly <) rule.
- **Behavior:** policies converge to mostly high replay (often the maximum 4), rediscovering fixed strong replay; all replay arms (fixed or RL) pay TaskC quality relative to no-replay. Meta-training costs 2,358-6,416 CPU-s per RL run vs 22-73 s fixed; no efficiency claim.
- **Preserved failures:** `attempt1_runner_error.txt` (parenthesis bug caught pre-run, 0 attempts); `attempt2_runner_error.txt` (independent review before analysis: RL action index not mapped to the frozen ratio set {0,1,2,4}; FIXED_R4 prev_action one-hot IndexError; summary omitted episode returns). Frozen v1 files/manifest unchanged; v3 fixed exactly these; planned unique runs remain 30.

## Verification and artifacts

- Independent verifier `src/h06rlc_verify_v3.py`: **PASS 6/6** (`experiments/h06_rl_credit_v1/verification.json`): 8 pre-run text hashes + dataset SHA256 `21a3a206fda7c2ea873ab49ad406e6378543cf0ebcc5b3908fe9b6c8057e5dd5`; archive 79 files / 943,206 bytes full hashes (data1, records30, model30, policy18); 30-run grid all ok; full evaluation replay of all 30 runs matches checkpoints/metrics/diagnostics max diff 0; summary, criteria, verdicts and ledger (30 new, prior 3,403, cumulative 3,433) recomputed. Meta-training trajectories are not replayed.
- Code: `src/h06rlc_freeze.py`, `src/h06rlc_runner.py`, `src/h06rlc_runner_v2.py`, `src/h06rlc_runner_v3.py`, `src/h06rlc_archive_manifest.py`, `src/h06rlc_verify.py`, `src/h06rlc_verify_v2.py`, `src/h06rlc_verify_v3.py`, reused frozen `src/model_kernel_v1.py`; config `configs/h06_rl_credit_v1.json`; prereg `preregistration/H06_RL_CREDIT_V1.md`; experiment `experiments/h06_rl_credit_v1/`; external archive `~/ARC_Library/ARC_AOS_h06_rl_credit_v1`.
- Limits: synthetic shared-basis three-task quadratic proxy, one width14 K1 A2 model (308 params), 8,000 updates/episode, replay counts {0,1,2,4}, 50 meta-episodes per RL seed/candidate, 3 fresh seeds, CPU NumPy ARC vs PyTorch policy (9 workers), probe-state MDP; stored-data replay assumed free; single-neuron ablation proxy only; no full circuit equivalence/cumulative-capability proof, unknown primitives, language/KV-cache/scaled architecture, biological or broad H06/R05/H08/R07/R12/final-target claim. All broad H/R claims remain NOT_VERIFIED.
