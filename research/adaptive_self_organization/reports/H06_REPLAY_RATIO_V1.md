# H06/R05/R12 replay-ratio sweep and RL over replay ratio v1 (P2 test) — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H06_REPLAY_RATIO_V1.md`; experiment: `../experiments/h06_replay_ratio_v1/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H06_REPLAY_RATIO_V1_NOT_SUPPORTED`**; **`H06_P2_PREDICTION_NOT_SUPPORTED`** under the frozen r=2 interior test, although the monotone tradeoff predicted by P2 is supported (retention improves and acquisition dilutes monotonically with replay ratio). RL replay-ratio arm **`H06_RL_REINFORCE_REPLAY_RATIO_NOT_SUPPORTED`**. Independent verifier v4 PASS6/6 full evaluation replay max diff0; new attempts15; cumulative ledger2,696.

Fresh data seed2026130500, model/policy seeds2026130501–0503. Two tasks (order_easy A, static B), Phase1 A3,000 updates + Phase2 B2,500 (10 blocks×250); per Phase2 update `loss=(lossB+r*lossA)/(1+r)`; arms NO_REPLAY/R1/R2/R4 fixed and REINFORCE choosing r∈{0,1,2,4} per block (7-dim state, log-reduction reward, 50 meta-episodes, greedy eval). Plain core width14/horizon6 308 params, batch32 lr.001 clip1 gate.01, CPU single thread/run9 workers. 15 runs all ok.

## Results (medians over3 seeds)

| Arm | A pass | B pass | A mean | B mean | Combined | cosAB | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|
| NO_REPLAY | 0/3 | 3/3 | 1.9157 | 0.00055248 | 0.95808 | −0.048 | 14.6 |
| REPLAY_R1 | 2/3 | 3/3 | 0.0037665 | 0.0013342 | **0.0025041** | +0.200 | 21.5 |
| REPLAY_R2 | 3/3 | 3/3 | 0.0030266 | 0.0021293 | 0.002578 | +0.257 | 27.7 |
| REPLAY_R4 | 3/3 | 2/3 | **0.0010768** | 0.0052481 | 0.0032056 | +0.422 | 40.8 |
| REINFORCE | 2/3 | 3/3 | 0.0037665 | 0.0021079 | 0.0025041 | +0.279 | 1165.3 |

- P2 tests: retention_monotone true (A .0037665≥.0030266≥.0010768), acquisition_dilution_monotone true (B .0013342≤.0021293≤.0052481), interior_optimum (frozen at r=2) false → P2 NOT_SUPPORTED. Descriptively the best fixed combined is r=1 (.0025041), so an interior optimum exists but not at the frozen r=2.
- RL: beats NO_REPLAY and R4, ties R1 (equal combined and pass count), loses to R2 on combined → NOT_SUPPORTED. Schedules settle near r=2–3.
- **cosAB increases with replay ratio** (−.048 → .200 → .257 → .422; RL .279), consistent with shared-solution alignment; r=4 alignment coincides with worse TaskB.
- **Interpretation:** the replay-ratio tradeoff is real and monotone (P2's mechanism supported), but the specific interior-optimum-at-2 prediction and RL superiority over fixed replay are not. Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h06rt_verify_v4.py`: **PASS 6/6** (`experiments/h06_replay_ratio_v1/verification.json`):10 pre-run text hashes + dataset SHA256 `6a8109c7c15347c26df0ac8745f6e0f0c90458fed73a935d39bc5e7ae7a83964`; archive34 files/443,614 bytes full hashes;15-run grid all ok; full replay matches checkpoints/metrics/diagnostics max diff0; summary, criteria, verdicts and ledger(15 new,prior2681,cumulative2696) recomputed.
- Code: `src/h06rt_freeze.py`, `src/h06rt_runner.py`, `src/h06rt_runner_v2.py`, `src/h06rt_archive_manifest.py`, `src/h06rt_verify.py`, `src/h06rt_verify_v2.py`, `src/h06rt_verify_v3.py`, `src/h06rt_verify_v4.py`, reused frozen `src/h16_sync_model.py`; config `configs/h06_replay_ratio_v1.json`; prereg `preregistration/H06_REPLAY_RATIO_V1.md`; experiment `experiments/h06_replay_ratio_v1/`; external archive `~/ARC_Library/ARC_AOS_h06_replay_ratio_v1`.
- Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch core width14 horizon6 308 params, Phase1 3,000 + Phase2 10 blocks×250 =5,500 updates, ratio sweep {0,1,2,4}, 50 meta-episodes for the one RL seed set, 5 arms×3 fresh seeds, parallel CPU workers, probe-state MDP; verifier replays evaluation episodes and diagnostics only, not meta-training trajectories; stored-data replay assumed free; single-neuron ablation/boundary and one-point gradient diagnostics only; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
