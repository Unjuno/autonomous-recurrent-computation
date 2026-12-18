# H03/R09/H06/R05/R12 RL-adaptive plasticity gating for three-task cumulative acquisition v1

Status: **COMPLETE — overall `H06_RL_PLASTICITY_GATING_NOT_SUPPORTED`; all three RL arms NOT_SUPPORTED. The fixed gating results are the informative part: `FIXED_FREEZE` (never update W or c during new tasks) preserved TaskA strongly (median .004774, 2/3 seeds pass) but blocked acquisition (TaskB 9.277, TaskC 5.96; only 2 task passes total); `FIXED_C_ONLY` could not learn new tasks at all (TaskC .11, 0/3 pass); `FIXED_W_ONLY` behaved like `FIXED_ALL` (combined 1.478 vs 1.386). Among RL arms, A2C achieved the best TaskA median (1.363 vs reference 2.273) but worsened TaskB (2.202 vs 1.399); REINFORCE 2.263/.6572; PPO 1.291/4.720. No RL arm improved both old and new tasks, so all fail. Independent verifier v4 PASS 6/6 full evaluation replay max diff 0.** New learning attempts **21** (7 arms ×3 fresh seeds); cumulative ledger **2,651** under user-authorized no-fixed-cap phase.

Fresh data seed `2026130200`, model/policy seeds `2026130201–0203`. Shared basis `b=[.5u²,.5v²,.5uv]`; fresh TaskA/B/C mixers; targets active times `[1,3,5]`. Shared ARC width14 K1 A2 horizon6 task-channel input, fixed readout, params308=W196+C112, MAC1176; Adam lr0.001,batch32,clip1, gate all3 outputs≤.01 per task, CPU single thread/run9 workers. Phase1 TaskA 2,500 updates; Stage2 TaskB 10 blocks×200; Stage3 TaskC 10 blocks×200 (6,500 total). Per block actions: 0 update W and c, 1 W only, 2 c only, 3 freeze. Fixed arms run constant actions; RL arms (REINFORCE/A2C/PPO) select per block (9-dim probe state, stage J reward, 50 meta-episodes, greedy eval). 21 runs all `ok`.

## Results (medians over 3 seeds; pass counts over 3 seeds×3 tasks, max 9)

| Arm | Task passes (/9) | All-3 pass (/3) | TaskA mean | TaskB mean | TaskC mean | Combined | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|
| FIXED_ALL (reference) | 3 | 0 | 2.273 | 1.399 | 0.0005649 | 1.386 | 16.2 |
| FIXED_W_ONLY | 3 | 0 | 3.131 | 1.303 | 0.001237 | 1.478 | 16.9 |
| FIXED_C_ONLY | 0 | 0 | 2.921 | 2.577 | 0.11 | 1.869 | 17.4 |
| FIXED_FREEZE | 2 | 0 | **0.004774** | 9.277 | 5.96 | 5.081 | 17.9 |
| REINFORCE | 2 | 0 | 2.263 | 0.6572 | 0.000933 | 1.311 | 887.8 |
| A2C | 3 | 0 | **1.363** | 2.202 | 0.000876 | **1.189** | 886.5 |
| PPO | 3 | 0 | 1.291 | 4.720 | 0.001145 | 2.377 | 854.2 |

- **Frozen criteria vs FIXED_ALL** (retention: A and B medians< with pass≥; acquisition: C median≤ with pass≥; composite: all-3 pass≥ and combined<; RL arm_supported requires all plus beating every fixed arm): no RL arm retained both A and B (A2C: A better but B worse; PPO: A better, B much worse; REINFORCE: B best but A only slightly better and passes 2<3). All `H06_RL_*_PLASTICITY_GATING_NOT_SUPPORTED`; overall NOT_SUPPORTED. Fixed arms: W_ONLY/C_ONLY/FREEZE `H06_PLASTICITY_FIXED_NOT_SUPPORTED`, ALL is reference.
- **Mechanistic read:** `c` alone (FIXED_C_ONLY) cannot acquire new tasks (C .11, 0/3) → the polynomial coefficients are not a sufficient plasticity substrate. Freezing (FIXED_FREEZE) protects the old task best but blocks new learning. W plasticity is necessary for acquisition, and no gating policy found a middle ground that keeps A while acquiring B/C. This matches the first-principles note: the circuit has a shared solution and the tasks compete for the same dominant subspace.
- **RL behavior:** policies collapsed to constants in most seeds (e.g., A2C/PPO seed0201 all freeze; REINFORCE seed0202 all action0) with occasional mixed sequences (A2C seed0202 alternating; PPO seed0203 mixed). RL CPU ~854–888 s vs 16–18 s fixed; no efficiency claim.
- **Preserved failures:** `attempt1_verify_error.txt` (frozen verifier kept old FIXED_ACTION names; verify_v2 fixed only that), `attempt2_runner_error.txt` (frozen runner crashed at criteria on nonexistent summary keys after all 21 records were written; runner_v2 reused records and fixed keys only), `attempt3_verify_error.txt` (verifier kept `len(runs)==18`; verify_v4 fixed only that literal).
- Toy proxy only; broad H03/R09/H06/R05/R12/final targets NOT_VERIFIED.

## Verification and limits

Independent verifier `h06pg_verify_v4.py`: **PASS 6/6**. Pre-run manifest8 text hashes+dataset SHA256 `b7384b181eb272dee538bdcf79d16f6002f2842a497224ad47128c90d054d09c`; archive52 files / 715,682 bytes full hashes (data1, records21, model checkpoints21, policy checkpoints9); 21-run grid all `ok`; full evaluation replay all21 from checkpoints with recorded gating actions matches state dicts/metrics/diagnostics max diff0; params308, summary, criteria, verdicts and ledger(21 new, prior2630, cumulative2651) recomputed. Limits: synthetic shared-basis three-task quadratic proxy, one width14 K1 A2 model308 params, Phase1 2,500+20 blocks×200=6,500 updates, four gating actions, 50 meta-episodes per RL seed, 3 fresh seeds, CPU NumPy ARC vs PyTorch policy (9 parallel workers; per-run CPU timing), probe-state MDP; verifier replays evaluation episodes and diagnostics only, not meta-training trajectories; single-neuron ablation proxy only; no biological plasticity validation, full circuit equivalence/cumulative-capability proof, unknown primitives, language/KV-cache/scaled architecture or broad H03/R09/H06/R05/R12/final-target claim.
