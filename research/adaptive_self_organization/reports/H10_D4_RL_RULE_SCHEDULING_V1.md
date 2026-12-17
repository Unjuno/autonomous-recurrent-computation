# H10/R11 D4 dihedral multi-view rule consistency with RL-adaptive equivariance-loss scheduling v1 — result report

Date: 2026-12-17 (Asia/Tokyo). Prereg: `../preregistration/H10_D4_RL_RULE_SCHEDULING_V1.md`; experiment: `../experiments/h10_d4_rl_rule_scheduling_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H10_D4_RL_RULE_CONSISTENCY_SUPPORTED`** narrow (A2C and PPO SUPPORTED all three criteria vs SUPERVISED; REINFORCE NOT_SUPPORTED on algebraic criterion). Independent verifier PASS 6/6 with evaluation replay max diff5.55e-17; new attempts15; cumulative ledger2,318.

Fresh data seed2026128600, model/policy seeds2026128601–8603. Raw uniform[-1,1]^2 split train2048/probe512/val512/test1024; targets times2/4/6 `[.25(u²−v²),.5uv,.25(u²+v²)]`; four views A=(u,v), B=rot90(-v,u), C=reflect_x(u,-v), D=reflect_diag(v,u), target signs `(+,+,+)`, `(-,-,+)`, `(+,-,+)`, `(-,+,+)`; identity `y1²+y2²−y3²=0`. ArcJEPA2Net width14/pred_hidden16/horizon6/EMAτ.99 params674; batch64,lr.003,clip1,12 blocks×250=3000 updates; actions λ_equiv∈{0,.05,.2}; state7 probe q/r/a+block+prev action; reward log reduction J=(q+r+a)/3;25 meta-episodes/RL seed; greedy held-out eval; CPU single thread per run with9 parallel workers.15 runs all ok, no failures.

## Results (medians over3 seeds)

| Arm | Val/Test pass | Median test mean NMSE | Median val mean | Equivariance error | Algebraic error | Joint objective | CKA | CPU s | Primary verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| SUPERVISED (λ0) | 3/3 | 0.00076723 | 0.00077573 | 0.00129455 | 0.00029435 | 0.00078117 | 0.4337 | 48.48 | baseline |
| FIXED_EQUIV (λ0.2) | 2/2 | 0.00050506 | 0.00051736 | 0.00111265 | 0.00061934 | 0.00073591 | 0.3677 | 48.63 | fixed baseline |
| REINFORCE | 3/3 | 0.00053649 | 0.00053788 | 0.00116408 | 0.00032874 | 0.00067643 | 0.5278 | 1318.28 | NOT_SUPPORTED |
| A2C | 3/3 | 0.00031049 | 0.00031433 | 0.00064679 | 0.00020566 | 0.00038765 | 0.5037 | 1307.92 | **SUPPORTED** |
| PPO | 3/3 | **0.00027242** | **0.00027871** | **0.00058000** | **0.00019932** | **0.00035058** | 0.5037 | 1308.30 | **SUPPORTED** |

- **Criteria vs SUPERVISED** (quality pass≥ & median test mean≤; median equivariance error<; median algebraic error<): REINFORCE quality true, equiv true, algebraic false (.00032874>.00029435) → NOT_SUPPORTED; A2C all true → SUPPORTED; PPO all true → SUPPORTED; overall `H10_D4_RL_RULE_CONSISTENCY_SUPPORTED` narrow.
- **Fixed baseline caveat:** FIXED_EQUIV λ0.2 passes test gate on only2/3 seeds (seed8602 fails one output), lowers equivariance slightly (.001113<.001295) but worsens algebraic identity (.000619>.000294); A2C/PPO descriptively improve all three metrics vs fixed-equivar too. PPO median test mean −64.5%, equivariance −55.2%, algebraic −32.3%, joint −55.1% vs SUPERVISED; A2C −59.5%, −50.0%, −30.1%, −50.4%. CKA rises .434→.504 (REINFORCE .528 but fails algebraic).
- **Schedules:** REINFORCE cycles `[1,0,2]×4`, `[2,1,0]×4`, `[1,2]×6`; A2C seed8601 `[2,1×11]`, seed8602 `[1,0×11]`, seed8603 `[1×12]`; PPO seed8601 `[2,0×11]`, seed8602 `[1,0×11]`, seed8603 `[1×12]`. RL CPU1307–1318s vs baseline48s (~27×), no efficiency claim. Synthetic four-view toy only; broad H10/R11/final targets remain NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h10d4_verify.py`: **PASS 6/6** (`experiments/h10_d4_rl_rule_scheduling_v1/verification.json`):8 pre-run text hashes + dataset SHA256 `f33c43e97b1e3293973b52464d00271199e67d0030ca9c94b94470515a59cc35`; archive40 files/313,536 bytes full hashes(data1,records15,model checkpoints15,policy checkpoints9);15-run grid all ok; evaluation replay all15 episodes from saved checkpoints matches schedules/13-entry probe traces/checkpoints max diff5.55e-17/metrics≤1e-6/params/summary/criteria/verdicts/ledger(15 new,prior2303,cumulative2318) recomputed. Meta-training trajectories not independently re-run.
- Code: `src/h10d4_freeze.py`, `src/h10d4_runner.py`, `src/h10d4_archive_manifest.py`, `src/h10d4_verify.py`, reused frozen `src/h10_arc_jepa_v2_model.py`; config `configs/h10_d4_rl_rule_scheduling_v1.json`; prereg `preregistration/H10_D4_RL_RULE_SCHEDULING_V1.md`; experiment `experiments/h10_d4_rl_rule_scheduling_v1/`; external archive `~/ARC_Library/ARC_AOS_h10_d4_rl_rule_scheduling_v1`.
- Limits: synthetic quadratic four-view D4 proxy, one width14 ArcJEPA2Net incl unused predictor params,12 blocks×250=3000 updates/episode, three discrete λ levels{0,.05,.2},25 meta-episodes/RL seed,3 fresh seeds, CPU PyTorch model vs MLP policy (9 parallel workers; per-run CPU timing), probe reward; verifier replays evaluation episodes only, not meta-training trajectories; no movement-cost/circuit sharing, language/KV-cache/scaled architecture, biological or broad H10/R11/final-target claim.
