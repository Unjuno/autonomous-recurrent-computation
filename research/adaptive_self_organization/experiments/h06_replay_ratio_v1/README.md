# H06/R05/R12 replay-ratio sweep and RL over per-block replay ratio v1 (P2 test)

Status: **COMPLETE — overall `H06_REPLAY_RATIO_V1_NOT_SUPPORTED`; `H06_P2_PREDICTION_NOT_SUPPORTED` under the frozen definition, though P2's monotone-tradeoff parts are supported: retention improved monotonically with replay ratio (median TaskA 0.0037665 → 0.0030266 → 0.0010768 for r=1,2,4) and new-task acquisition diluted monotonically (TaskB 0.0013342 → 0.0021293 → 0.0052481). The frozen interior-optimum test required r=2 to be the best combined, but the best combined median among fixed arms was r=1 (0.0025041 vs 0.002578 at r=2 and 0.0032056 at r=4; no-replay 0.95808), so the specific r=2 interior prediction failed. REINFORCE matched r=1's combined median exactly (0.0025041) and beat NO_REPLAY and R4 but not R1/R2 → `H06_RL_REINFORCE_REPLAY_RATIO_NOT_SUPPORTED`. Independent verifier v4 PASS 6/6 full evaluation replay max diff 0.** New learning attempts **15** (5 arms ×3 fresh seeds); cumulative ledger **2,696** under user-authorized no-fixed-cap phase.

Fresh data seed `2026130500`, model/policy seeds `2026130501–0503`. Two tasks (order_easy A, static mixer B), Phase1 A 3,000 updates then Phase2 B 2,500 updates (10 blocks×250). Per Phase2 update `loss=(lossB + r*lossA)/(1+r)` with r A-minibatches. Arms NO_REPLAY, REPLAY_R1/R2/R4 fixed, REINFORCE choosing r∈{0,1,2,4} per block (7-dim probe state, log-reduction reward, 50 meta-episodes, greedy eval). Plain ARC core width14/horizon6, 308 params, Adam lr0.001, batch32, clip1, gate .01, CPU single thread/run9 workers. 15 runs all `ok`.

## Results (medians over 3 seeds)

| Arm | A pass | B pass | A mean | B mean | Combined | cosAB | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|
| NO_REPLAY | 0/3 | 3/3 | 1.9157 | 0.00055248 | 0.95808 | −0.048 | 14.6 |
| REPLAY_R1 | 2/3 | 3/3 | 0.0037665 | 0.0013342 | **0.0025041** | +0.200 | 21.5 |
| REPLAY_R2 | 3/3 | 3/3 | 0.0030266 | 0.0021293 | 0.002578 | +0.257 | 27.7 |
| REPLAY_R4 | 3/3 | 2/3 | **0.0010768** | 0.0052481 | 0.0032056 | +0.422 | 40.8 |
| REINFORCE | 2/3 | 3/3 | 0.0037665 | 0.0021079 | 0.0025041 | +0.279 | 1165.3 |

- **Frozen P2 tests:** `retention_monotone` true, `acquisition_dilution_monotone` true, `interior_optimum` (r=2) false → P2 NOT_SUPPORTED. Honest note: an interior optimum does exist descriptively at r=1 (best combined), so P2's qualitative tradeoff holds while its frozen r=2 form fails.
- **RL arm:** beats NO_REPLAY (pass≥, combined .0025041 < .95808) and R4 (.0032056), does not beat R1 (equal combined .0025041, equal pass count) or R2 (.002578). Verdict NOT_SUPPORTED. RL schedules by seed: all2, mostly2 with late3s, alternating0/3 - policies settle near r=2–3.
- **cosAB rises with replay ratio** (−.048 at r0 → .200 → .257 → .422 at r4), and RL .279: heavier old-task replay makes final task gradients more aligned, consistent with the shared-solution picture; higher alignment coincides with worse TaskB at r4.
- **Interpretation:** the replay-ratio tradeoff is real and monotone (supporting P2's mechanism), the best fixed balance is r=1 in this proxy, and the RL policy does not exceed fixed replay. Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.

## Verification and limits

Independent verifier `h06rt_verify_v4.py`: **PASS 6/6**. Pre-run manifest10 text hashes+dataset SHA256 `6a8109c7c15347c26df0ac8745f6e0f0c90458fed73a935d39bc5e7ae7a83964`; archive34 files / 443,614 bytes full hashes (data1, records15, model checkpoints15, policy3); 15-run grid all `ok`; verifier replays Phase1 3,000 updates plus Phase2 blocks with recorded replay actions from seeds/RNG, matches checkpoints/metrics/diagnostics max diff0; summary, criteria (P2 tests), verdicts and ledger(15 new, prior2681, cumulative2696) recomputed. Preserved failures: `attempt1_runner_error.txt` (missing `active_times` key; v2 constant (1,3,5)), `attempt2_verify_error.txt` (missing probe arrays; v3 two lines), `attempt3_verify_error.txt` (torch vs kernel final metrics; v4 kernel path only). Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch core width14 horizon6 308 params, Phase1 3,000 + Phase2 10 blocks×250 =5,500 updates, ratio sweep {0,1,2,4}, 50 meta-episodes for the one RL seed set, 5 arms×3 fresh seeds, 6/9 parallel CPU workers, probe-state MDP; verifier replays evaluation episodes and diagnostics only, not meta-training trajectories; stored-data replay assumed free; single-neuron ablation/boundary and one-point gradient diagnostics only; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
