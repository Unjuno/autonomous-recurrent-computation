# H10/R11 D4 dihedral multi-view rule consistency with RL-adaptive equivariance-loss scheduling v1 — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**15** (5 arms ×3 fresh seeds); prior cumulative ledger2,303 -> **2,318**
(no fixed cap).

## Scope

Prior `h10_rotation_rule_v4` tested a two-view 90° rotation proxy with fixed
penalties; `h10_rl_rotation_rule_v6` showed narrow REINFORCE/A2C support for
RL-scheduled two-view equivariance-loss weights. This v1 extends to a
**four-view dihedral D4 group-action task** requiring one minimal ARC-JEPA
model to satisfy task quality, multi-view equivariance across rotation/reflection
transformations, and the Pythagorean algebraic identity, with RL adaptively
scheduling the equivariance-loss coefficient across blocks. Fresh data/seeds;
synthetic quadratic proxy only; no language/KV-cache/circuit-sharing theorem,
full dihedral-group invariance proof or broad H10/R11/final-target claim.

## Frozen task and model

- Fresh data seed `2026128600`; fresh model/policy seeds `2026128601..8603`.
  Raw (u,v) uniform[-1,1]^2 split train2048, probe512, validation512, test1024.
  Base targets at times2/4/6: `y1=.25(u²−v²)`, `y2=.5uv`, `y3=.25(u²+v²)`.
  Four views from every raw pair: A=(u,v) signs `(+,+,+)`, B=rot90=(-v,u)
  signs `(-,-,+)`, C=reflect_x=(u,−v) signs `(+,-,+)`, D=reflect_diag=(v,u)
  signs `(-,+,+)`; targets for each view are sign_v*targets(A). Pythagorean
  identity `y1²+y2²−y3²=0` holds for every view. Dataset raw SHA256 in pre-run
  manifest.
- Model frozen `ArcJEPA2Net` width14,pred_hidden16,horizon6,EMA τ0.99
  (`src/h10_arc_jepa_v2_model.py`), params W196+pred478=674; Adam lr0.003,
  clip1.0,batch64, CPU single thread per run (9 parallel workers for RL runs;
  per-run CPU timing recorded).
- Episode: **12 blocks ×250 updates =3,000 updates**. Every update samples one
  train minibatch, forms all4 views, runs all4 forward_raw, task loss is mean
  squared error across all4 views (all three outputs), plus
  `lambda_equiv * mean_{v in B,C,D}(mean((o_v − sign_v*o_A)²))`; actions map
  to `lambda_equiv ∈ {0.0,0.05,0.2}`. Probe split (never test) computes
  `q=mean view task NMSE`, `r=mean nonidentity-view equivariance error`,
  `a=mean view algebraic residual²/denom`; state 7-dim
  `[log1p(q),log1p(r),log1p(a),block/blocks,prev_action_onehot3]`; combined
  probe objective `J=(q+r+a)/3`; reward
  `log((J_before+1e-6)/(J_after+1e-6))`. Policy MLP state7→32→32→3 Tanh
  actor+critic, Adam lr0.003,gamma0.95,entropy0.01,xavier init.
  RL meta-training 25 episodes/seed from fresh model init
  `meta_seed=seed+100000+ep*101`, RNG `meta_seed+900000`; greedy held-out
  evaluation on fresh init seed `seed`, RNG `seed+900000`.
- Arms (5×3=15 runs): `SUPERVISED` fixed lambda0 (action0), `FIXED_EQUIV`
  fixed lambda0.2 (action2) run one evaluation episode; RL arms
  `REINFORCE`,`A2C`,`PPO` train/save policies and use greedy actions on
  evaluation; PPO uses episodes_per_update5, epochs4, clip0.2.

## Frozen criteria and verdicts

- Final metrics on validation/test both/all views: per-output NMSE across4
  views×3 outputs (gate all12 outputs NMSE≤0.01), mean across12 outputs
  `final_val_mean`/`final_test_mean`, test
  `equivariance_error=mean_{v in B,C,D}(mean((o_v−sign_v*o_A)²*invvar))`,
  `algebraic_identity_error=mean_view(mean(residual²)/denom)`, latent CKA
  mean between view A last hidden state and other views, joint objective
  `(test_mean+equiv_error+alg_error)/3`, action sequence and probe trace.
- Summary per arm over3 seeds: val/test pass counts, medians of final test
  mean/val mean, equivariance error, algebraic error, joint objective, CKA,
  action sequences by seed, params, median CPU.
- For each RL arm compare to `SUPERVISED`: `quality_preserved` iff test pass
  count ≥ SUPERVISED and median final_test_mean ≤ SUPERVISED;
  `equivariance_improved` iff median equivariance_error < SUPERVISED;
  `algebraic_improved` iff median algebraic_error < SUPERVISED;
  `arm_supported` iff all three. Per-arm verdict
  `H10_D4_{ARM}_RULE_CONSISTENCY_SUPPORTED` iff arm_supported else
  `_NOT_SUPPORTED`; overall
  `H10_D4_RL_RULE_CONSISTENCY_SUPPORTED` iff at least one RL arm supported
  else `_NOT_SUPPORTED`. Descriptive criteria vs fixed `FIXED_EQUIV`
  (quality, lower equivariance, lower algebraic) reported, not part of
  primary verdict. No post-hoc threshold changes.

## Limits

Synthetic quadratic four-view D4 proxy, one width14 ArcJEPA2Net including
unused predictor params,12 blocks×250 =3,000 updates/episode, only three
discrete lambda levels{0,0.05,0.2},25 meta-episodes per RL seed,3 fresh seeds,
CPU NumPy/PyTorch ARC model vs PyTorch MLP policy, probe-split reward; verifier
replays all evaluation episodes from saved model/policy checkpoints but does
not re-run meta-training trajectories independently. No movement-cost/circuit
sharing, language/KV-cache/scaled architecture/biological validation or broad
H10/R11/final-target claim.

## Artifacts

`src/h10d4_freeze.py`, `src/h10d4_runner.py`,
`src/h10d4_archive_manifest.py`, `src/h10d4_verify.py`,
config `configs/h10_d4_rl_rule_scheduling_v1.json`,
`experiments/h10_d4_rl_rule_scheduling_v1/`,
`reports/H10_D4_RL_RULE_SCHEDULING_V1.md`.
