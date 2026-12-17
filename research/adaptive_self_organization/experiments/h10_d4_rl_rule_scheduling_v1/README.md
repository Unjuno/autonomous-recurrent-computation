# H10/R11 D4 dihedral multi-view rule consistency with RL-adaptive equivariance-loss scheduling v1

Status: **COMPLETE — overall `H10_D4_RL_RULE_CONSISTENCY_SUPPORTED` (narrow; driven by A2C and PPO, both satisfy quality preservation, equivariance improvement and algebraic-identity improvement vs SUPERVISED on D4 four-view quadratic proxy). REINFORCE preserves quality and improves equivariance but fails algebraic criterion; fixed λ0.2 ROT_EQUIV misses task gate on one seed. Independent verifier PASS 6/6 with evaluation replay max diff 5.55e-17.** New learning attempts **15** (5 arms ×3 fresh seeds); cumulative ledger **2,318** under user-authorized no-fixed-cap phase.

Fresh data seed `2026128600`, model/policy seeds `2026128601–8603`. Raw uniform[-1,1]^2 split train2048/probe512/validation512/test1024. Targets at times2/4/6 `[0.25(u²−v²), 0.5uv, 0.25(u²+v²)]`; four D4 views A=(u,v), B=rot90=(-v,u), C=reflect_x=(u,−v), D=reflect_diag=(v,u) with target signs `(+,+,+)`, `(-,-,+)`, `(+,-,+)`, `(-,+,+)`; Pythagorean identity `y1²+y2²−y3²=0`. Frozen `ArcJEPA2Net` width14,pred_hidden16,horizon6,EMAτ0.99 params674=W196+pred478; batch64,Adam lr0.003,clip1,12 blocks×250 =3,000 updates/episode; actions λ_equiv∈{0,0.05,0.2}; state7 `[log1p(q),log1p(r),log1p(a),block/blocks,prev_action_3]`; reward log reduction `J=(q+r+a)/3` on probe split (never test); 25 meta-episodes/RL seed; greedy held-out eval; CPU single thread per run with 9 parallel workers. 15 runs all `ok`, no failures.

## Results (medians over 3 seeds)

| Arm | Val/Test pass | Median test mean NMSE | Median val mean | Equivariance error | Algebraic error | Joint objective | CKA | CPU s | Primary verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| SUPERVISED (λ0) | 3/3 | 0.00076723 | 0.00077573 | 0.00129455 | 0.00029435 | 0.00078117 | 0.4337 | 48.48 | baseline |
| FIXED_EQUIV (λ0.2) | 2/2 | 0.00050506 | 0.00051736 | 0.00111265 | 0.00061934 | 0.00073591 | 0.3677 | 48.63 | fixed baseline |
| REINFORCE | 3/3 | 0.00053649 | 0.00053788 | 0.00116408 | 0.00032874 | 0.00067643 | 0.5278 | 1318.28 | NOT_SUPPORTED |
| A2C | 3/3 | 0.00031049 | 0.00031433 | 0.00064679 | 0.00020566 | 0.00038765 | 0.5037 | 1307.92 | **SUPPORTED** |
| PPO | 3/3 | **0.00027242** | **0.00027871** | **0.00058000** | **0.00019932** | **0.00035058** | 0.5037 | 1308.30 | **SUPPORTED** |

- **Frozen criteria vs SUPERVISED** (all three required): quality_preserved (pass count≥ and median test mean≤), equivariance_improved (< median equiv error), algebraic_improved (< median alg error):
  - REINFORCE quality true, equivariance true, **algebraic false** (.00032874>.00029435) → `H10_D4_REINFORCE_RULE_CONSISTENCY_NOT_SUPPORTED`.
  - A2C quality true, equivariance true, algebraic true → `H10_D4_A2C_RULE_CONSISTENCY_SUPPORTED`.
  - PPO quality true, equivariance true, algebraic true → `H10_D4_PPO_RULE_CONSISTENCY_SUPPORTED`.
  - Overall `H10_D4_RL_RULE_CONSISTENCY_SUPPORTED` iff ≥1 RL arm supported → **SUPPORTED (narrow)**.
- **Fixed baseline caveat:** FIXED_EQUIV λ0.2 passes test gate on only2/3 seeds (seed8602 fails; median test mean .000505 < SUP but one output >gate on one seed), equivariance slightly lower than SUP but algebraic substantially worse (.000619>, SUP .000294); adaptive RL A2C/PPO improve all three metrics simultaneously vs both SUPERVISED and fixed-equivar descriptively.
- **Magnitude:** PPO median test mean −64.5% vs SUPERVISED, equivariance error −55.2%, algebraic error −32.3%, joint objective −55.1%; A2C −59.5%, −50.0%, −30.1%, −50.4%. CKA rises .434→.504 for A2C/PPO; REINFORCE .528 but misses algebraic criterion.
- **Schedules:** REINFORCE seed8601 `[1,0,2]×4`, seed8602 `[2,1,0]×4`, seed8603 `[1,2]×6`; A2C seed8601 `[2,1×11]`, seed8602 `[1,0×11]`, seed8603 `[1×12]`; PPO seed8601 `[2,0×11]`, seed8602 `[1,0×11]`, seed8603 `[1×12]`. A2C/PPO mostly settle on λ0.05 or zero after an initial exploratory λ0.2/0.05 block; RL CPU ~1307–1318s vs baselines ~48s (~27×), no efficiency claim. Four-view toy proxy only; broad H10/R11 remains NOT_VERIFIED.

## Verification and limits

Independent verifier `h10d4_verify.py`: **PASS 6/6**. Pre-run manifest8 text hashes+dataset SHA256 `f33c43e97b1e3293973b52464d00271199e67d0030ca9c94b94470515a59cc35`; archive40 files / 313,536 bytes full-hash checked (data1,records15,model checkpoints15,policy checkpoints9);15-run grid all `ok`; verifier replays all15 full evaluation episodes from saved model/policy checkpoints with greedy/fixed actions, matches 12-block action sequences and 13-entry probe traces, final checkpoints max diff5.55e-17, val/test NMSE/pass/means, equivariance/algebraic errors, CKA and joint objective max diff≤1e-6; params, summary, criteria, verdicts and ledger(15 new,prior2303,cumulative2318) recomputed. Limits: synthetic quadratic four-view D4 proxy, one width14 ArcJEPA2Net including unused predictor params,12 blocks×250=3,000 updates/episode, only three discrete λ levels{0,0.05,0.2},25 meta-episodes per RL seed,3 fresh seeds, CPU PyTorch model vs MLP policy (9 parallel workers; per-run CPU timing reported), probe-split reward; verifier replays evaluation episodes only, not meta-training trajectories. No movement-cost/circuit sharing, language/KV-cache/scaled architecture/biological or broad H10/R11/final-target claim.
