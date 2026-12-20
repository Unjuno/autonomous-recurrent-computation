# H06/R05 RL credit-assignment and replay-allocation study v1

Status: **COMPLETE — overall `H06_RL_CREDIT_V1_NOT_SUPPORTED`.** All 30 runs `ok`. No RL arm passed the frozen support criterion because acquisition (`TaskC`) was not preserved relative to no-replay for any RL arm, even though every RL arm improved old-task retention. `PPO_GAE95_KL` was the only RL arm that beat all four fixed replay controls (r0/r1/r2/r4) on the combined-median criterion. Independent verifier v3 PASS 6/6 with full evaluation replay max diff 0. New learning attempts **30** (10 arms x 3 fresh seeds); cumulative ledger **3,433** under the user-authorized no-fixed-cap phase.

Fresh data seed `2026134900`, model/policy seeds `2026134901..4903`. Raw uniform[-1,1]^2 split train2048/probe512/validation512/test2048. Shared basis `b=[.5u^2,.5v^2,.5uv]`; fixed fresh TaskA/B/C mixers; targets at active times `[1,3,5]`. Shared ARC width14 K1 A2 horizon6 task-channel input, fixed readout, params308=W196+C112, analytic MAC1176/example; Adam lr0.001, batch32, clip1, gate all3 outputs NMSE<=0.01 per task, CPU single thread per run (9 parallel workers; per-run CPU timing).

Training protocol: Phase 1 TaskA 3,000 updates; stages 2 (TaskB, old pool [A]) and 3 (TaskC, old pool [A,B]) each 10 blocks x 250 updates = 2,500; total 8,000 updates/episode. Each stage-2/3 update draws one current-task minibatch and `r` replay minibatches round-robin over the old pool, then applies `(g_current + sum g_replay)/(1+r)`. Controller action set is the frozen ratio set `r in {0,1,2,4}` (action index a maps to ratio `ratios[a]`, recorded as `action_to_ratio`). Probe state 9-dim `[log1p(qA),log1p(qB),log1p(qC),stage,block/blocks,prev_action_onehot4]`; `J=(qA+qB+qC)/3`; shaped reward is potential-based `F=0.95*Phi(s')-Phi(s)` with `Phi=-log(J+1e-6)`; terminal-only reward is the total log reduction at the final transition.

## Arms (10 x 3 seeds = 30 runs)

Fixed controls: `FIXED_R0`, `FIXED_R1`, `FIXED_R2` (2:1 old:current), `FIXED_R4`.
RL arms: `REINFORCE_TERMINAL` (terminal reward), `REINFORCE_SHAPED` (potential-based shaping), `A2C_GAE95`, `PPO_GAE95`, `PPO_GAE95_KL` (KL anchor to the initial policy, coefficient annealed 1.0->0.1 over the 10 PPO updates), `PPO_GAE95_BEST3` (3 candidates at seed+1,000,000*b, select by mean return of the last 10 meta-training episodes, evaluate greedily, save only the selected policy). 50 meta-training episodes per RL seed/candidate; greedy evaluation on a fresh init seed.

## Results (medians over 3 seeds; pass counts over 3 seeds)

| Arm | A pass | B pass | C pass | Total (/9) | All-3 (/3) | A mean | B mean | C mean | Combined | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FIXED_R0 | 0/3 | 0/3 | 3/3 | 3 | 0 | 2.1600 | 1.31386 | 0.00059186 | 1.15823 | 22 |
| FIXED_R1 | 3/3 | 0/3 | 3/3 | 6 | 0 | 0.00096958 | 1.59435 | 0.00090034 | 0.53293 | 35 |
| FIXED_R2 | 2/3 | 2/3 | 2/3 | 6 | 2 | 0.0018468 | 0.0027175 | 0.0019282 | 0.0021642 | 48 |
| FIXED_R4 | 3/3 | 2/3 | 2/3 | 7 | 2 | 0.0014025 | 0.0026654 | 0.0033151 | 0.0024610 | 73 |
| REINFORCE_TERMINAL | 3/3 | 2/3 | 2/3 | 7 | 2 | 0.0014025 | 0.0026654 | 0.0033151 | 0.0024610 | 2391 |
| REINFORCE_SHAPED | 2/3 | 2/3 | 2/3 | 7 | 2 | 0.0017753 | 0.0039088 | 0.0021773 | 0.0026204 | 2693 |
| A2C_GAE95 | 2/3 | 2/3 | 2/3 | 6 | 2 | 0.0013298 | 0.0030280 | 0.0023855 | 0.0021407 | 2459 |
| PPO_GAE95 | 2/3 | 2/3 | 2/3 | 6 | 2 | 0.0013298 | 0.0030280 | 0.0020643 | 0.0021407 | 2358 |
| PPO_GAE95_KL | 2/3 | 2/3 | 3/3 | 7 | 2 | 0.0018005 | 0.0020252 | 0.0025977 | 0.0021411 | 2422 |
| PPO_GAE95_BEST3 | 2/3 | 2/3 | 2/3 | 6 | 2 | 0.0017753 | 0.0039088 | 0.0021773 | 0.0026204 | 6416 |

- **Frozen criteria:** RL `retention_improved` true for all six arms; `acquisition_preserved` false for all (C median under replay .00206-.00332 > no-replay .000592, though C pass counts are 2-3 of 3); `beats_all_fixed` true only for `PPO_GAE95_KL`; `arm_supported` false for all -> `H06_RL_CREDIT_V1_NOT_SUPPORTED`.
- **Fixed controls:** FIXED_R2 and FIXED_R4 improve retention vs FIXED_R0 but both fail acquisition_preserved -> `H06_FIXED_R2/R4_NOT_SUPPORTED`; FIXED_R1 fails both.
- **Credit contrasts:** all five NOT_SUPPORTED (`shaping_vs_terminal`, `gae_vs_shaping`, `ppo_vs_a2c`, `kl_vs_ppo`, `best3_vs_ppo`). A2C_GAE95/PPO_GAE95 have lower combined medians than REINFORCE but equal pass counts; KL vs plain PPO differs by pass counts (7 vs 6) not by median.
- **Behavior:** every RL policy converges to mostly high replay (2-4, often the maximum 4) in later blocks and to r2 in the final stage; the policies rediscover the fixed strong-replay regime. Protecting old tasks costs TaskC quality: C median is worse than the no-replay reference in every replay arm.
- **Cost:** RL meta-training costs 2,358-6,416 CPU-s per run vs 22-73 s for fixed arms; no efficiency claim.
- **Preserved failures:** attempt1 (`attempt1_runner_error.txt`): parenthesis bug in the frozen v1 runner `final_metrics`, caught in pre-run smoke (0 learning attempts). attempt2 (`attempt2_runner_error.txt`): independent read-only review before analysis found (a) RL action indices were used directly as replay counts so RL could pick r=3 and never r=4, and (b) FIXED_R4 crashed with IndexError writing prev_action=4 into a 4-wide one-hot. Frozen v1 files and manifest unchanged; v3 fixed exactly these (action index -> frozen ratio set, prev-action one-hot over action indices, episode returns added to the summary). Planned unique runs remain 30.

## Verification and limits

Independent verifier `h06rlc_verify_v3.py`: **PASS 6/6**. Pre-run manifest 8 text hashes + dataset SHA256 `21a3a206fda7c2ea873ab49ad406e6378543cf0ebcc5b3908fe9b6c8057e5dd5`; archive 79 files / 943,206 bytes full hashes (data1, records30, model checkpoints30, policy checkpoints18); 30-run grid all `ok`; verifier replays every evaluation episode (Phase 1 + both replay stages) from seeds/minibatch RNG with the recorded action/ratio sequences for all 30 runs, matches checkpoints, probe traces, final metrics and neuron-ablation diagnostics max diff 0; params, summary, criteria, verdicts and ledger (30 new, prior 3,403, cumulative 3,433) recomputed. Meta-training trajectories are not replayed. Limits: synthetic shared-basis three-task quadratic proxy, one width14 K1 A2 model (308 params), 8,000 updates/episode, 50 meta-episodes per RL seed/candidate, 3 fresh seeds, CPU NumPy ARC vs PyTorch policy, probe-state MDP; stored-data replay assumed free; single-neuron ablation proxy only; no full circuit equivalence/cumulative-capability proof, unknown primitives, language/KV-cache/scaled architecture, biological or broad H06/R05/H08/R07/R12/final-target claim.
