# H06/R05/H08/R07/R12 RL-adaptive rehearsal blending for three-task cumulative acquisition v1 — result report

Date: 2026-12-17 (Asia/Tokyo). Prereg: `../preregistration/H06_RL_REHEARSAL_SCHEDULING_V1.md`; experiment: `../experiments/h06_rl_rehearsal_scheduling_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H06_RL_REHEARSAL_SCHEDULING_NOT_SUPPORTED`**; all three RL arms `..._NOT_SUPPORTED`. Independent verifier PASS 6/6 full evaluation replay max diff0; new attempts18; cumulative ledger2,279.

Fresh data seed2026128300, model/policy seeds2026128301–8303. Raw uniform[-1,1]^2 split train2048/probe512/validation512/test2048. Shared basis `b=[.5u²,.5v²,.5uv]`; new full-rank mixers TaskA/TaskB/TaskC as frozen; targets active times[1,3,5]. Shared ARC width14 K1 A2 horizon6 task-channel input, fixed readout, params308=W196+C112, analytic MAC1176/example, batch32 lr.001 clip1 gate all three outputs NMSE≤.01 per task, CPU single thread per run in parallel processes. Phase1 TaskA2,500 updates; Stage2 TaskB10 blocks×200; Stage3 TaskC10 blocks×200; total6,500 updates. Actions:0 current-only,1 equal joint over seen tasks,2 current-weighted joint (current weight2/prior1 normalized). State8 dims `[log1p(qA),log1p(qB),log1p(qC),stage,block/blocks,prev_action_3]`; reward log reduction of stage J;50 meta-episodes per RL seed; greedy held-out eval.18 runs all ok.

## Results (medians over3 seeds; pass counts over3 seeds×3 tasks max9)

| Arm | Val/Test pass (/9) | All-3 pass (/3) | TaskA test mean | TaskB test mean | TaskC test mean | Combined test mean | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|
| FIXED_CURRENT_ONLY | 3/3 | 0/3 | 3.12349 | 2.24092 | 0.00056479 | 1.45884 | 4.91 |
| FIXED_EQUAL_JOINT | 4/4 | 1/3 | 0.006276 | 0.004750 | 0.008712 | **0.006579** | 9.14 |
| FIXED_CURRENT_WEIGHTED | 4/4 | 1/3 | 0.009793 | 0.007623 | 0.004671 | 0.007362 | 9.13 |
| REINFORCE | 4/4 | 1/3 | 0.006276 | 0.004750 | 0.008712 | 0.006579 | 407.05 |
| A2C | 4/4 | 1/3 | 0.006276 | 0.004750 | 0.008712 | 0.006579 | 436.73 |
| PPO | 4/4 | 1/3 | 0.006276 | 0.004750 | 0.008712 | 0.006579 | 384.09 |

- Per-seed A/B/C test pass flags and combined test means: seed8301 fixed current-only `001` 1.4588; all joint/RL arms `000` .01360 (TaskC mean .0238 misses gate). Seed8302 fixed current-only `001` 1.3490; all joint/RL arms `111` (equal joint .0018059, weighted .0019766, REINFORCE .0018606, A2C .0019766, PPO .0019591). Seed8303 fixed current-only `001` 1.8909; equal joint/all RL `010` .006579; weighted `001` .0073623.
- **Fixed equal joint strongly rescues retention** vs current-only sequential training (combined median1.4588→.006579; TaskA/B test means3.12/2.24→.00628/.00475; all-three-pass seed8302), but 2/3 seeds still miss gate on at least one task. Current-weighted joint slightly worse median .007362 and loses B/A passes on seed8303.
- **Frozen criteria** (RL test pass count≥ baseline AND median combined test mean< baseline): all three RL arms beat `FIXED_CURRENT_ONLY` and `FIXED_CURRENT_WEIGHTED` but **tie, not strictly beat, `FIXED_EQUAL_JOINT`** (.006579 equal; pass count4 equal) → `H06_RL_REINFORCE_REHEARSAL_SCHEDULING_NOT_SUPPORTED`, `H06_RL_A2C_REHEARSAL_SCHEDULING_NOT_SUPPORTED`, `H06_RL_PPO_REHEARSAL_SCHEDULING_NOT_SUPPORTED`; overall `H06_RL_REHEARSAL_SCHEDULING_NOT_SUPPORTED`.
- **Schedules:** REINFORCE seed8301/8303 all1, seed8302 `[1,2,1,2,1,2,1,2,1,2,1×10]`; A2C seed8301/8303 all1, seed8302 all2; PPO seed8301/8303 all1, seed8302 `[2×14,1×6]`. Policies mostly collapse to fixed equal-joint or current-weighted schedules; RL CPU384–437s vs baseline5–9s. No adaptive advantage beyond fixed equal joint in this proxy; negative result preserved. Broad H06/R05/H08/R07/R12/final targets remain NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h06rr_verify.py`: **PASS 6/6** (`experiments/h06_rl_rehearsal_scheduling_v1/verification.json`):8 pre-run text hashes + dataset SHA256 `72c21319726d9478b4568a006af4c4d6f51727fcebccb9e5faac1d9d6b10dac5`; archive46 files/690,258 bytes full hashes(data1,records18,model checkpoints18,policy checkpoints9);18-run grid all ok; verifier independently replays all18 full evaluation episodes from saved model/policy checkpoints (Phase1 2500+20×200=6500 updates with greedy/fixed actions and per-action gradient mixtures), matches actions, 21-entry probe traces, final checkpoints max diff0, all-task NMSE/pass/means/combined/pass counts max diff0; params/MAC, summary, criteria, verdicts and ledger(18 new,prior2261,cumulative2279) recomputed. Meta-training trajectories not independently re-run.
- Code: `src/h06rr_freeze.py`, `src/h06rr_runner.py`, `src/h06rr_archive_manifest.py`, `src/h06rr_verify.py`, reused frozen `src/model_kernel_v1.py`; config `configs/h06_rl_rehearsal_scheduling_v1.json`; prereg `preregistration/H06_RL_REHEARSAL_SCHEDULING_V1.md`; experiment `experiments/h06_rl_rehearsal_scheduling_v1/`; external archive `~/ARC_Library/ARC_AOS_h06_rl_rehearsal_scheduling_v1`.
- Limits: synthetic shared-basis three-task quadratic proxy, one width14 K1 A2 model308 params, Phase1 2500+Stage2/3 20×200 total6500, three fixed action modes,50 meta-episodes per RL seed,3 fresh seeds, CPU NumPy ARC vs PyTorch policy (parallel runs; per-run CPU timing), probe-state MDP and behavioral NMSE retention only; verifier replays evaluation episodes only, not meta-training trajectories; no circuit-level ablation/equivalence or cumulative-capability proof, unknown primitive discovery, build/transport/contention economics, language/KV-cache/scaled architecture, biological or broad H06/R05/H08/R07/R12/final-target claim. Broad claims remain NOT_VERIFIED.
