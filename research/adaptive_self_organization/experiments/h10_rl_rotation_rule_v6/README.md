# H10/R11 RL-adaptive equivariance-loss scheduling for rotation rule consistency v6

Status: **COMPLETE — `H10_RL_ROTATION_RULE_CONSISTENCY_SUPPORTED` (narrow; driven by REINFORCE and A2C; PPO NOT_SUPPORTED on strict rotation criterion tie). Independent verifier v2 PASS 6/6 with full evaluation-episode replay max diff 0; all 15 runs test pass.** New learning attempts **15** (5 arms × 3 fresh seeds); cumulative ledger **2,243** under user-authorized no-fixed-cap phase.

Fresh data seed `2026128100`, model/policy seeds `2026128101..8103`. Raw uniforms[-1,1]^2 split train2048/probe512/validation512/test1024; targets at times2/4/6 `[0.25(u²−v²),0.5uv,0.25(u²+v²)]`; view B rotation `(-v,u)`, target transform `(-y0,−y1,+y2)`, algebraic identity `y0²+y1²−y2²=0`. `ArcJEPA2Net` width14, pred_hidden16, horizon6, EMA τ0.99, batch64, Adam lr0.003, clip1, gate all six outputs NMSE≤0.01, CPU single thread per run (independent processes executed concurrently). Each episode 12 blocks×250 updates=3,000 updates; actions λ_equiv∈{0.0,0.1,0.5}. RL meta-training 25 episodes per seed with probe-split reward `log((J_before+1e-6)/(J_after+1e-6))`, `J=(q_probe+r_probe+a_probe)/3`, 7-dim state `[log1p(q),log1p(r),log1p(a),block/blocks,prev_action_onehot3]`; then greedy held-out evaluation. Params 674 = W196 + unused predictor478. 15 runs all `ok`, no censoring.

## Results (medians over 3 seeds)

| Arm | Val/Test pass | Median test mean NMSE | Median val mean NMSE | Rotation error | Algebraic error | Joint objective | CKA | CPU s | Primary verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| SUPERVISED (λ=0) | 3/3 | 0.00047715 | 0.00043367 | 0.00103411 | 0.00054874 | 0.00071157 | 0.6738 | 18.08 | baseline |
| ROT_EQUIV (λ=0.5) | 3/3 | 0.00062531 | 0.00056773 | 0.00120087 | 0.00035260 | 0.00072626 | 0.5593 | 18.20 | fixed baseline |
| REINFORCE | 3/3 | **0.00029029** | **0.00026620** | **0.00066415** | 0.00034365 | **0.00043270** | 0.6747 | 431.38 | **SUPPORTED** |
| A2C | 3/3 | 0.00042519 | 0.00038859 | 0.00096192 | 0.00052196 | 0.00063636 | 0.6626 | 427.98 | **SUPPORTED** |
| PPO | 3/3 | 0.00047715 | 0.00043367 | 0.00103411 | **0.00021716** | 0.00066020 | 0.6738 | 402.30 | NOT_SUPPORTED |

- Frozen criteria vs SUPERVISED, all three required: `quality_preserved` (test pass count ≥ and median test mean ≤ SUPERVISED), `rotation_improved` (< SUPERVISED median), `algebraic_improved` (< SUPERVISED median).
  - REINFORCE: quality true, rotation true, algebraic true → `H10_RL_REINFORCE_ROTATION_RULE_CONSISTENCY_SUPPORTED`.
  - A2C: quality true, rotation true, algebraic true → `H10_RL_A2C_ROTATION_RULE_CONSISTENCY_SUPPORTED`.
  - PPO: quality true, algebraic true, **rotation false** (median .00103411 equals SUPERVISED .00103411, not strict `<`) → `H10_RL_PPO_ROTATION_RULE_CONSISTENCY_NOT_SUPPORTED`.
  - Overall `H10_RL_ROTATION_RULE_CONSISTENCY_SUPPORTED` iff ≥1 RL arm supported → **SUPPORTED** (narrow).
- **PPO tie detail:** PPO seed8101 greedy actions are all 0 (identical to SUPERVISED seed8101 trajectory, making its metrics and median exactly equal SUPERVISED seed8101/SUP median); PPO seed8102 schedules [0,0,2×10], seed8103 [1×12]; only the strict `<` median rotation criterion blocks support despite its much lower median algebraic error. Descriptive vs fixed ROT_EQUIV: all three RL arms preserve quality and lower rotation; REINFORCE and PPO also lower algebraic error, A2C algebraic error is not lower than ROT_EQUIV.
- **Eval greedy schedules by seed:**
  - REINFORCE: seed8101 `[0×5,1×7]`; seed8102 `[1,0,0,0,2×8]`; seed8103 `[2×12]`.
  - A2C: seed8101 `[0,1×11]`; seed8102 `[1,0,1,0×9]`; seed8103 `[2,2,2,0×9]`.
  - PPO: seed8101 `[0×12]`; seed8102 `[0,0,2×10]`; seed8103 `[1×12]`.
- **Magnitude/reliability caveat:** REINFORCE median test mean is 39.2% below SUPERVISED; A2C 10.9% below. Gains are inconsistent across seeds (REINFORCE seed8103 collapses to fixed action2 identical to ROT_EQUIV; A2C seed8103 schedules early λ.5 then λ0 and ends with worst test .001600). All arms pass gate 3/3. RL CPU 400–431 s vs baselines ~18 s (~25×); no efficiency claim. Tiny fixed-phi proxy only; broad H10/R11 remains NOT_VERIFIED.
- **Preserved failure:** frozen v1 runner trained all 15 planned runs and saved checkpoints, then crashed before records with `KeyError 'final_val_nmse'` because validation metric keys were `final_validation_*` (`attempt1_runner_error.txt`). Frozen v1 runner/verify/config/manifest unchanged; `h10rl_runner_v2.py` and `h10rl_verify_v2.py` fixed only validation key names; planned unique 15 runs completed.

## Verification and limits

Independent verifier `h10rl_verify_v2.py`: **PASS 6/6**. Pre-run manifest8 text hashes+dataset SHA256 `5dffffdb87779c21b8fb3857d9e892315880952fff42d967235c3af2737c1975`; archive40 files / 404,515 bytes full-hash checked (data1,records15,model checkpoints15,policy checkpoints9);15-run grid all `ok`; verifier replays all15 full evaluation episodes from saved model/policy checkpoints with greedy/fixed actions, matches recorded 12-block action sequences and probe traces, final checkpoints max diff0, val/test NMSE/pass/means, rotation/algebraic errors, CKA and joint objective max diff0; params, summary, criteria, verdicts and ledger(15 new, prior2228, cumulative2243) recomputed. Limits: synthetic quadratic rotation proxy, one width14 model including unused JEPA predictor params,12 blocks×250 updates=3,000 updates/episode, only three discrete λ levels{0,0.1,0.5}, 25 meta-episodes per RL seed,3 fresh seeds, CPU PyTorch MLP policy vs PyTorch model (runs executed in parallel; per-run CPU timing reported), probe-split reward; verifier replays evaluation episodes only, not meta-training trajectories. No movement-cost/sharing theorem, language/KV-cache/scaled architecture/biological or broad H10/R11/final-target claim.
