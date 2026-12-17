# H10/R11 D4 four-view rule consistency with RL-selected task/JEPA/equivariance loss modes v2 — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H10_D4_JEPA_RL_RULE_V2.md`; experiment: `../experiments/h10_d4_jepa_rl_rule_v2/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H10_D4J_RL_RULE_CONSISTENCY_NOT_SUPPORTED`**; all three RL arms NOT_SUPPORTED. Independent verifier PASS 6/6 evaluation replay max diff0; new attempts18; cumulative ledger2,462.

Fresh data seed2026129100, model/policy seeds2026129101–9103. D4 four-view quadratic task with Pythagorean identity; ArcJEPA2Net width14/pred_hidden16/horizon6/EMAτ.99 params674; batch64, lr.003, clip1, 10 blocks×250=2,500 updates; actions0 task /1 task+JEPA.1 /2 task+equiv.05 /3 both; 9-dim probe state; reward log reduction J=(q+r+a)/3; 15 meta-episodes/RL seed; greedy eval; CPU single thread/run9 workers.18 runs all ok, no failures.

## Results (medians over3 seeds)

| Arm | Val/Test pass | Test mean NMSE | Val mean | Equivariance error | Algebraic error | Joint objective | CKA | JEPA pred MSE | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SUPERVISED | 3/3 | 0.00077283 | 0.00074009 | 0.00099461 | 0.00041485 | 0.00072743 | 0.3696 | 0.05819 | 98.11 |
| FIXED_JEPA | 3/3 | **0.00069934** | **0.00062180** | **0.00089808** | **0.00037231** | **0.00065658** | **0.5796** | **0.01889** | 153.67 |
| FIXED_EQUIV | 3/3 | 0.00085357 | 0.00081401 | 0.00125167 | 0.00041722 | 0.00084082 | 0.3765 | 0.05708 | 99.94 |
| REINFORCE | 3/3 | 0.00085357 | 0.00081401 | 0.00125167 | 0.00041722 | 0.00084082 | 0.3765 | 0.04713 | 1976.06 |
| A2C | 3/3 | 0.00125415 | 0.00121640 | 0.00190944 | 0.00095620 | 0.00137327 | 0.5796 | 0.04058 | 2033.03 |
| PPO | 3/3 | 0.00085357 | 0.00081401 | 0.00125167 | 0.00041722 | 0.00084082 | 0.3765 | 0.05708 | 2012.50 |

- Criteria vs SUPERVISED (quality pass≥ & median test mean≤; median equiv<; median alg<): REINFORCE quality false (.000854>.000773), equiv false, alg false → NOT_SUPPORTED; A2C all false → NOT_SUPPORTED; PPO all false → NOT_SUPPORTED; overall `H10_D4J_RL_RULE_CONSISTENCY_NOT_SUPPORTED`.
- **Descriptive:** FIXED_JEPA (task+JEPA) had best medians on all six reported metrics (test .000699, equiv .000898, alg .000372, joint .000657, CKA .580, JEPA pred MSE .0189) vs SUPERVISED (.000773/.000995/.000415/.000727/.370/.0582) at CPU153.7 vs98.1s. RL arms did not consistently choose it: REINFORCE seeds all2/all2/all1; A2C [2×4,0,1×5]/all1/[2,0,...]; PPO all2/[2,1×9]/all2.
- All 18 runs passed the task gate 3/3; failures for RL are relative-criteria failures (not quality-gate failures). Policies collapsed to constant schedules matching fixed modes; RL CPU ~2,000s vs ~98–154s fixed, no efficiency claim. Toy proxy only; broad H10/R11/final targets remain NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h10d4j_verify.py`: **PASS 6/6** (`experiments/h10_d4_jepa_rl_rule_v2/verification.json`):8 pre-run text hashes + dataset SHA256 `faa23ed96d4af2c3b38def82bb588d8cbd7622eb87cde4f2e3cd9784da1da76d`; archive46 files/349,969 bytes full hashes(data1,records18,model18,policy9);18-run grid all ok; full evaluation replay all18 from checkpoints matches schedules/11-entry probe traces/checkpoints max diff0/metrics max diff0/params/summary/criteria/verdicts/ledger(18 new,prior2444,cumulative2462) recomputed. Meta-training trajectories not independently re-run.
- Code: `src/h10d4j_freeze.py`, `src/h10d4j_runner.py`, `src/h10d4j_archive_manifest.py`, `src/h10d4j_verify.py`, reused frozen `src/h10_arc_jepa_v2_model.py`; config `configs/h10_d4_jepa_rl_rule_v2.json`; prereg `preregistration/H10_D4_JEPA_RL_RULE_V2.md`; experiment `experiments/h10_d4_jepa_rl_rule_v2/`; external archive `~/ARC_Library/ARC_AOS_h10_d4_jepa_rl_rule_v2`.
- Limits: synthetic quadratic four-view D4 proxy, one width14 ArcJEPA2Net incl predictor params, 10 blocks×250=2,500 updates/episode, four discrete loss modes, 15 meta-episodes per RL seed, 3 fresh seeds, CPU PyTorch model vs MLP policy (9 parallel workers; per-run CPU timing), probe reward; verifier replays evaluation episodes only, not meta-training trajectories; no theorem, language/KV-cache/circuit-sharing/scaled architecture, biological or broad H10/R11/final-target claim.
