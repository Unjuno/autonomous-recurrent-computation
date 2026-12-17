# H10/R11 RL-adaptive equivariance-loss scheduling for rotation rule consistency v6 — result report

Date: 2026-12-17 (Asia/Tokyo). Prereg: `../preregistration/H10_RL_ROTATION_RULE_V6.md`; experiment: `../experiments/h10_rl_rotation_rule_v6/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H10_RL_ROTATION_RULE_CONSISTENCY_SUPPORTED`** narrow, driven by **REINFORCE** (`H10_RL_REINFORCE_ROTATION_RULE_CONSISTENCY_SUPPORTED`) and **A2C** (`H10_RL_A2C_ROTATION_RULE_CONSISTENCY_SUPPORTED`); PPO `H10_RL_PPO_ROTATION_RULE_CONSISTENCY_NOT_SUPPORTED` on strict rotation-median tie. Independent verifier v2 PASS 6/6 with evaluation replay max diff0; new attempts15; cumulative ledger2,243.

Fresh data seed2026128100, model/policy seeds2026128101–8103. Raw uniform[-1,1]^2 split train2048/probe512/validation512/test1024; targets times2/4/6 `[0.25(u²−v²),0.5uv,0.25(u²+v²)]`; view B 90° rotation `(-v,u)`, target transform `(-y0,−y1,+y2)`, algebraic identity `y0²+y1²−y2²=0`. ArcJEPA2Net width14/pred_hidden16/horizon6/EMAτ0.99, batch64, lr0.003, clip1, gate all six outputs NMSE≤0.01, CPU single thread per run (parallel processes). Episode=12 blocks×250 updates=3,000 updates; action maps λ_equiv∈{0.0,0.1,0.5}; RL25 meta-episodes/seed with probe-split reward `log((J_before+1e-6)/(J_after+1e-6))`, `J=(q+r+a)/3`, 7-dim state `[log1p(q),log1p(r),log1p(a),block/blocks,prev_action_onehot3]`; greedy held-out eval. Params674=W196+unused predictor478. All15 runs ok, no censoring; all arms final val/test pass3/3.

## Results (medians over 3 seeds)

| Arm | Val/Test pass | Median test mean NMSE | Median val mean NMSE | Rotation error | Algebraic error | Joint objective | CKA | CPU s | Primary verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| SUPERVISED (λ=0) | 3/3 | 0.00047715 | 0.00043367 | 0.00103411 | 0.00054874 | 0.00071157 | 0.6738 | 18.08 | baseline |
| ROT_EQUIV (λ=0.5) | 3/3 | 0.00062531 | 0.00056773 | 0.00120087 | 0.00035260 | 0.00072626 | 0.5593 | 18.20 | fixed baseline |
| REINFORCE | 3/3 | **0.00029029** | **0.00026620** | **0.00066415** | 0.00034365 | **0.00043270** | 0.6747 | 431.38 | **SUPPORTED** |
| A2C | 3/3 | 0.00042519 | 0.00038859 | 0.00096192 | 0.00052196 | 0.00063636 | 0.6626 | 427.98 | **SUPPORTED** |
| PPO | 3/3 | 0.00047715 | 0.00043367 | 0.00103411 | **0.00021716** | 0.00066020 | 0.6738 | 402.30 | NOT_SUPPORTED |

- **Primary frozen criteria vs SUPERVISED** (all required): quality_preserved (test pass count≥ and median test mean≤), rotation_improved (< median rotation error), algebraic_improved (< median algebraic error).
  - REINFORCE quality true, rotation true, algebraic true → supported.
  - A2C quality true, rotation true, algebraic true → supported.
  - PPO quality true, algebraic true, **rotation false** (0.00103411 equals SUPERVISED, strict `<` required) → not supported.
  - Overall `H10_RL_ROTATION_RULE_CONSISTENCY_SUPPORTED` iff at least one RL arm supported → supported (narrow).
- **PPO tie explanation:** PPO seed8101 greedy schedule is all0 identical to SUPERVISED seed8101, making its test/rotation/val mean exactly equal SUPERVISED; its seed8102 is [0,0,2×10] and seed8103 [1×12], so median rotation exactly equals SUPERVISED median rather than lower; median algebraic error is much lower (.00021716). Descriptive vs fixed ROT_EQUIV: all three RL arms preserve quality and lower rotation; REINFORCE and PPO lower algebraic too, A2C does not (.00052196>.00035260).
- **Greedy eval schedules by seed:** REINFORCE seed8101 `[0×5,1×7]`, seed8102 `[1,0,0,0,2×8]`, seed8103 `[2×12]`; A2C seed8101 `[0,1×11]`, seed8102 `[1,0,1,0×9]`, seed8103 `[2,2,2,0×9]`; PPO seed8101 `[0×12]`, seed8102 `[0,0,2×10]`, seed8103 `[1×12]`.
- **Magnitude/reliability caveat:** REINFORCE median test mean 39.2% below SUPERVISED; A2C 10.9% below. Per-seed behavior heterogeneous: REINFORCE seed8103 collapses to fixed action2 (identical metrics to ROT_EQUIV seed8103, CKA .156), A2C seed8103 ends with worst test .001600 and rotation .003256. Both supported arms rely on medians across3 seeds; RL CPU400–431 s vs baseline18 s (~25×), no efficiency claim. Fixed penalty ROT_EQUIV again fails quality vs SUPERVISED and improves only algebraic error, showing adaptive schedules can avoid fixed-penalty tradeoff on these seeds.
- **Preserved failure:** frozen v1 runner trained all15 planned runs and saved all checkpoints/policies but crashed before records with KeyError `final_val_nmse` due validation key naming (`attempt1_runner_error.txt`); v1 scripts/config/manifest unchanged; `h10rl_runner_v2.py` and `h10rl_verify_v2.py` fixed key names only; planned unique runs remain15.

## Verification and artifacts

- Independent verifier `src/h10rl_verify_v2.py`: **PASS 6/6** (`experiments/h10_rl_rotation_rule_v6/verification.json`): 8 pre-run text hashes + dataset SHA256 `5dffffdb87779c21b8fb3857d9e892315880952fff42d967235c3af2737c1975`; archive40 files/404,515 bytes full hashes(data1,records15,model checkpoints15,policy checkpoints9); 15-run grid all ok; verifier independently replays all15 evaluation episodes from saved model/policy checkpoints with greedy/fixed actions, matches 12-block action sequences and probe traces, final checkpoint tensors max diff0, final val/test NMSE/pass/means, rotation/algebraic errors, CKA and joint objective max diff0; params, summary, criteria, verdicts and ledger(15 new,prior2228,cumulative2243) recomputed. Meta-training trajectories are not independently re-run (policy checkpoint hashes and recorded25 episode returns checked).
- Code: `src/h10rl_freeze.py`, `src/h10rl_runner.py`, `src/h10rl_runner_v2.py`, `src/h10rl_archive_manifest.py`, `src/h10rl_verify.py`, `src/h10rl_verify_v2.py`, reused frozen `src/h10_arc_jepa_v2_model.py`; config `configs/h10_rl_rotation_rule_v6.json`; prereg `preregistration/H10_RL_ROTATION_RULE_V6.md`; experiment `experiments/h10_rl_rotation_rule_v6/`; external archive `~/ARC_Library/ARC_AOS_h10_rl_rotation_rule_v6`.
- Limits: synthetic quadratic rotation proxy, one width14 model including unused JEPA predictor params,12 blocks×250 updates=3,000 updates/episode, only three discrete λ levels{0,0.1,0.5},25 meta-episodes per RL seed,3 fresh seeds, CPU PyTorch MLP policy vs PyTorch model (independent runs executed in parallel; per-run CPU timing reported), probe-split reward; verifier replays evaluation episodes only, not meta-training trajectories; no movement-cost/sharing theorem, language/KV-cache/scaled architecture/biological or broad H10/R11/final-target claim. Broad H10/R11 remains NOT_VERIFIED.
