# H10/R11 RL-adaptive equivariance-loss scheduling for rotation rule consistency v6 — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed 2,000 cap superseded). Bounded new learning attempts
**15** (5 arms ×3 fresh seeds); prior cumulative ledger 2,228 -> **2,243**
(no fixed cap).

## Scope

Prior `h10_rotation_rule_v4` showed fixed rotation-equivariance loss penalties
gave mixed results (all arms passed task quality gate; fixed penalty and
combined JEPA failed full rule-consistency criteria). This v6 asks whether a
lightweight **RL policy can adaptively schedule the equivariance penalty
weight across training blocks** to satisfy task quality, rotation equivariance
and algebraic-identity criteria simultaneously. Fresh dataset/seeds; fixed
baselines plus REINFORCE, A2C and PPO schedulers. Synthetic quadratic rotation
proxy only; no language/KV-cache/circuit-sharing/theorem or broad H10/R11/
final-target claim.

## Frozen task and model

- Fresh data seed `2026128100`; fresh model/policy seeds `2026128101..8103`.
  Raw (u,v) uniform[-1,1]^2 split train2048, probe512, validation512, test1024.
  Targets at times 2,4,6: `y1=.25(u²−v²)`, `y2=.5uv`, `y3=.25(u²+v²)`. View B
  is 90° rotation `(-v,u)`, exact target transform `T(y)=(−y1,−y2,+y3)`, and
  algebraic identity `y1²+y2²−y3²=0`. Dataset raw SHA256 in pre-run manifest.
- Model `ArcJEPA2Net` width14, pred_hidden16, horizon6, EMA tau0.99 (frozen
  `src/h10_arc_jepa_v2_model.py`), params W196 + unused predictor478 = 674;
  Adam lr0.003, clip1.0, batch64, CPU single thread per run (independent runs
  may execute in parallel processes with timing recorded per run).
- Training episode: **12 blocks × 250 updates = 3,000 updates/episode**. Each
  update samples one train minibatch, runs both views, task loss
  `mean((oa−ya)²+(ob−yb)²)` plus `lambda_equiv * mean((ob−oa*[-1,-1,1])²)`.
  Discrete actions map to `lambda_equiv ∈ {0.0, 0.1, 0.5}`.
- Probe state (validation-only probe split, never test): compute normalized
  probe task NMSE mean across both views `q`, rotation error `r`, algebraic
  residual `a`; state is 7-dim `[log1p(q),log1p(r),log1p(a),block/blocks,
  onehot(prev_action)_3]`. Combined probe objective `J=(q+r+a)/3`; block reward
  `log((J_before+1e-6)/(J_after+1e-6))`. Policy is MLP state7→32→32→3
  (Tanh; actor+critic heads), Adam lr0.003, gamma0.95, entropy_coef0.01,
  xavier init, policy hidden32. RL meta-training: 25 episodes per RL seed,
  each from fresh model init `meta_seed=seed+100000+ep*101` and RNG
  `meta_seed+900000`; predictions sampled from policy during meta-training.
  Then greedy evaluation on a fresh held-out model initialization
  `torch.manual_seed(seed)` and RNG `seed+900000`.
- Arms (5×3=15 runs): `SUPERVISED` (fixed lambda0.0), `ROT_EQUIV` (fixed
  lambda0.5), `REINFORCE`, `A2C`, `PPO` (adaptive lambda schedule). Baselines
  run the single evaluation episode only; RL arms additionally save policy
  checkpoints. PPO uses `ppo_episodes_per_update=5`, `ppo_epochs=4`,
  `ppo_clip=0.2` as prior RL studies.

## Frozen criteria and verdicts

- Final metrics on held-out test (and validation): per-output NMSE both views
  (gate all six outputs NMSE≤0.01), mean NMSE across both views, rotation
  equivariance error `mean((ob−oa*T)^2 * invvar)`, algebraic identity residual
  normalized by train denominator, latent CKA descriptive, joint objective
  `(test_mean + rot_err + alg_err)/3`.
- Summary per arm over 3 seeds: val/test pass counts, medians of final test
  mean, val mean, rotation error, algebraic error, joint objective, action
  sequences by seed, params, median CPU.
- For each RL arm compare to `SUPERVISED`: `quality_preserved` iff test pass
  count ≥ SUPERVISED and median final test mean ≤ SUPERVISED; `rotation_improved`
  iff median rotation error < SUPERVISED; `algebraic_improved` iff median
  algebraic error < SUPERVISED; `arm_supported` iff all three. Per-arm verdict
  `H10_RL_{ARM}_ROTATION_RULE_CONSISTENCY_SUPPORTED` iff arm_supported else
  `_NOT_SUPPORTED`. Overall
  `H10_RL_ROTATION_RULE_CONSISTENCY_SUPPORTED` iff at least one RL arm is
  supported; else `_NOT_SUPPORTED`. Descriptive criteria vs fixed `ROT_EQUIV`
  (quality, lower rotation, lower algebraic) are reported but not part of the
  primary verdict. No threshold changes after outcomes.

## Limits

Synthetic quadratic rotation proxy, one width14 model with unused JEPA
predictor params, 12 blocks ×250 updates=3,000 updates/episode, only three
discrete lambda levels {0,0.1,0.5}, 25 meta-episodes per RL seed, 3 fresh
seeds, CPU-only MLP policy, probe-split reward; verifier replays all
evaluation episodes from saved policy/model checkpoints but does not re-run
meta-training trajectories independently. No movement-cost/sharing theorem,
language/KV-cache/scaled-architecture/biological or broad H10/R11/final-target
claim.

## Artifacts

`src/h10rl_freeze.py`, `src/h10rl_runner.py`,
`src/h10rl_archive_manifest.py`, `src/h10rl_verify.py`,
config `configs/h10_rl_rotation_rule_v6.json`,
`experiments/h10_rl_rotation_rule_v6/`,
`reports/H10_RL_ROTATION_RULE_V6.md`.
