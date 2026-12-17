# H10/R11 D4 four-view rule consistency with RL-selected task/JEPA/equivariance loss modes v2

Status: **COMPLETE — overall `H10_D4J_RL_RULE_CONSISTENCY_NOT_SUPPORTED`. All 18 runs `ok` and all arms passed the task gate 3/3, but no RL arm strictly beat SUPERVISED on quality: REINFORCE/PPO medians exactly equal FIXED_EQUIV (.00085357) and A2C is worse (.00125415) than SUPERVISED (.00077283); no RL arm improved equivariance or algebraic medians vs SUPERVISED. Descriptively FIXED_JEPA had the best medians across test mean, equivariance, algebraic, joint objective, CKA and JEPA prediction MSE. Policies mostly collapsed to fixed modes (REINFORCE/PPO mostly action2, A2C mixed). Independent verifier PASS 6/6 evaluation replay max diff 0.** New learning attempts **18** (6 arms ×3 fresh seeds); cumulative ledger **2,462** under user-authorized no-fixed-cap phase.

Fresh data seed `2026129100`, model/policy seeds `2026129101–9103`. Raw uniform[-1,1]^2 split train2048/probe512/validation512/test1024. D4 four-view quadratic task A=(u,v), B=rot90(-v,u), C=reflect_x(u,−v), D=reflect_diag(v,u); target signs `(+,+,+),(-,-,+),(+,-,+),(-,+,+)`; Pythagorean identity `y1²+y2²−y3²=0`. `ArcJEPA2Net` width14/pred_hidden16/horizon6/EMAτ0.99 params674; batch64, lr0.003, clip1, 10 blocks×250=2,500 updates; four loss modes by action: 0=(λ_j0,λ_e0) task, 1=(0.1,0) task+JEPA, 2=(0,0.05) task+equivariance, 3=(0.1,0.05) task+both; probe state 9 dims `[log1p(q),log1p(r),log1p(a),log1p(jpm),block/blocks,prev_action_4]`; reward log reduction of `J=(q+r+a)/3`; 15 meta-episodes per RL seed; greedy held-out eval; CPU single thread per run (9 parallel workers). 18 runs all `ok`, no failures.

## Results (medians over 3 seeds)

| Arm | Val/Test pass | Test mean NMSE | Val mean | Equivariance error | Algebraic error | Joint objective | CKA | JEPA pred MSE | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SUPERVISED | 3/3 | 0.00077283 | 0.00074009 | 0.00099461 | 0.00041485 | 0.00072743 | 0.3696 | 0.05819 | 98.11 |
| FIXED_JEPA | 3/3 | **0.00069934** | **0.00062180** | **0.00089808** | **0.00037231** | **0.00065658** | **0.5796** | **0.01889** | 153.67 |
| FIXED_EQUIV | 3/3 | 0.00085357 | 0.00081401 | 0.00125167 | 0.00041722 | 0.00084082 | 0.3765 | 0.05708 | 99.94 |
| REINFORCE | 3/3 | 0.00085357 | 0.00081401 | 0.00125167 | 0.00041722 | 0.00084082 | 0.3765 | 0.04713 | 1976.06 |
| A2C | 3/3 | 0.00125415 | 0.00121640 | 0.00190944 | 0.00095620 | 0.00137327 | 0.5796 | 0.04058 | 2033.03 |
| PPO | 3/3 | 0.00085357 | 0.00081401 | 0.00125167 | 0.00041722 | 0.00084082 | 0.3765 | 0.05708 | 2012.50 |

- **Frozen criteria vs SUPERVISED** (all three required): quality_preserved (pass count≥ and median test mean≤), equivariance_improved (< median), algebraic_improved (< median):
  - REINFORCE: quality false (.000854>.000773), equivariance false, algebraic false → `H10_D4J_REINFORCE_RULE_CONSISTENCY_NOT_SUPPORTED`.
  - A2C: all false → `H10_D4J_A2C_RULE_CONSISTENCY_NOT_SUPPORTED`.
  - PPO: all false → `H10_D4J_PPO_RULE_CONSISTENCY_NOT_SUPPORTED`.
  - Overall `H10_D4J_RL_RULE_CONSISTENCY_NOT_SUPPORTED`.
- **Descriptive (not frozen criteria):** FIXED_JEPA task+JEPA mode gave the best medians on every reported quality/rule/state metric (test .000699 vs SUP .000773; equiv .000898 vs .000995; alg .000372 vs .000415; joint .000657 vs .000727; CKA .580 vs .370; JEPA pred MSE .0189 vs .0582), though at higher CPU153.7 vs98.1 s. RL arms did not discover this mode consistently: REINFORCE/PPO mostly chose action2 (equivariance) or action1, A2C mixed including action0.
- **Schedules by seed:** REINFORCE `[2×10]/[2×10]/[1×10]`; A2C `[2,2,2,2,0,1×5]/[1×10]/[2,0,2,0,2,0,2,0,2,0]`; PPO `[2×10]/[2,1×9]/[2×10]`. All RL medians coincide with a fixed mode on most metrics, i.e. policies collapsed to constant schedules.
- **Interpretation:** on this fresh D4 proxy, fixed task+JEPA training is descriptively strongest and raises both latent CKA and lowers JEPA prediction MSE without hurting output-rule metrics, but RL adaptive loss-mode selection failed to beat plain supervised training on the frozen criteria and mostly collapsed to fixed schedules. RL CPU ~2,000 s vs ~98–154 s fixed; no efficiency claim. Toy proxy only; broad H10/R11 remains NOT_VERIFIED.

## Verification and limits

Independent verifier `h10d4j_verify.py`: **PASS 6/6**. Pre-run manifest8 text hashes+dataset SHA256 `faa23ed96d4af2c3b38def82bb588d8cbd7622eb87cde4f2e3cd9784da1da76d`; archive46 files / 349,969 bytes full-hash checked (data1,records18,model checkpoints18,policy checkpoints9); 18-run grid all `ok`; verifier replays all18 evaluation episodes from saved model/policy checkpoints (fixed/greedy actions, per-action loss mixtures, EMA target updates), matches action sequences, 11-entry probe traces, final checkpoints max diff0, val/test NMSE/pass/means, equivariance/algebraic errors, CKA, JEPA prediction MSE and joint objective max diff0; params, summary, criteria, verdicts and ledger(18 new, prior2444, cumulative2462) recomputed. Limits: synthetic quadratic four-view D4 proxy, one width14 ArcJEPA2Net including predictor params, 10 blocks×250=2,500 updates/episode, four discrete loss modes, 15 meta-episodes per RL seed, 3 fresh seeds, CPU PyTorch model vs MLP policy (9 parallel workers; per-run CPU timing reported), probe-split reward; verifier replays evaluation episodes only, not meta-training trajectories. No theorem, language/KV-cache/circuit-sharing/scaled architecture/biological or broad H10/R11/final-target claim.
