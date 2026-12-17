# H10/R11 D4 four-view rule consistency with RL-selected task/JEPA/equivariance loss modes v2 — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**18** (6 arms ×3 fresh seeds); prior cumulative ledger2,444 -> **2,462**
(no fixed cap).

## Scope

Prior `h10_d4_rl_rule_scheduling_v1` scheduled equivariance-loss weight only on
D4 four-view quadratic proxy and found narrow A2C/PPO output-rule support;
prior JEPA studies showed latent state alignment can dissociate from output
rule agreement. This v2 asks whether an RL controller selecting among
**task-only, task+EMA-JEPA, task+equivariance, task+both** modes per block can
simultaneously satisfy task quality, equivariance and algebraic-identity
criteria while tracking latent JEPA prediction/CKA. Fresh data/seeds; synthetic
proxy only; no theorem, language/KV-cache/circuit-sharing or broad H10/R11/
final-target claim.

## Frozen task and model

- Fresh data seed `2026129100`; fresh model/policy seeds `2026129101..9103`.
  Raw uniform[-1,1]^2 split train2048/probe512/validation512/test1024.
  Base targets times2/4/6 `[.25(u²−v²),.5uv,.25(u²+v²)]`; four D4 views
  A=(u,v), B=rot90(-v,u), C=reflect_x(u,−v), D=reflect_diag(v,u) with signs
  `(+,+,+),(-,-,+),(+,-,+),(-,+,+)` and Pythagorean identity `y1²+y2²−y3²=0`.
  Frozen `ArcJEPA2Net` width14,pred_hidden16,horizon6,EMAτ0.99 params674;
  Adam lr0.003,clip1,batch64, CPU single thread per run (9 parallel workers).
- Episode **10 blocks ×250 =2,500 updates**. Actions map to
  `(lambda_jepa,lambda_equiv)`: 0=(0,0) task only, 1=(0.1,0) task+JEPA,
  2=(0,0.05) task+equivariance, 3=(0.1,0.05) task+both. Update loss:
  task MSE mean4 views; if JEPA>0, forward target model on views B,C,D and add
  `lambda_jepa * mean_{v in B,C,D,t=0..5} mean((pred(hA_t)−h_v_target_t)²)`;
  if equiv>0 add `lambda_equiv * mean_{v in B,C,D} mean((o_v−sign_v*o_A)²)`.
  `net.update_target()` every step. Probe state 9-dim
  `[log1p(q),log1p(r),log1p(a),log1p(jpm_probe),block/blocks,
  prev_action_onehot4]` where q=probe task NMSE, r=equiv error, a=algebraic
  residual, jpm_probe=current-current view predictor MSE; reward log reduction
  `J=(q+r+a)/3`. Policy MLP9→32→32→4, Adam lr0.003,gamma0.95,entropy0.01,
  xavier; PPO episodes_per_update5,epochs4,clip0.2. RL meta-training 15
  episodes/seed (meta_seed=seed+100000+ep*101, RNG meta_seed+900000); greedy
  eval on fresh init seed `seed`, RNG seed+900000.
- Arms (6×3=18): `SUPERVISED` fixed action0, `FIXED_JEPA` fixed action1,
  `FIXED_EQUIV` fixed action2; RL arms `REINFORCE`,`A2C`,`PPO` policy-selected
  actions. Baselines run eval episode only; RL save policy checkpoint.

## Frozen criteria and verdicts

- Final metrics val/test per-output NMSE across4 views×3 outputs (gate all12
  ≤0.01), mean `final_val_mean`/`final_test_mean`, test `equivariance_error`,
  `algebraic_identity_error`, latent CKA (view A vs others), JEPA prediction
  MSE (current-current view predictor), joint objective
  `(test_mean+equiv+alg)/3`, action sequence/probe trace.
- Summary per arm over3 seeds: val/test pass counts, medians of final test
  mean/val mean, equivariance, algebraic, joint objective, CKA, JEPA pred MSE,
  action sequences, params, median CPU.
- For each RL arm vs `SUPERVISED`: `quality_preserved` iff test pass count≥
  and median test mean≤; `equivariance_improved` iff median equiv<;
  `algebraic_improved` iff median alg<; `arm_supported` iff all3. Per-arm
  verdict `H10_D4J_{ARM}_RULE_CONSISTENCY_SUPPORTED` if supported else
  `_NOT_SUPPORTED`; overall
  `H10_D4J_RL_RULE_CONSISTENCY_SUPPORTED` iff any RL arm supported else
  `_NOT_SUPPORTED`. Descriptive criteria vs FIXED_JEPA/FIXED_EQUIV reported;
  no threshold changes.

## Limits

Synthetic quadratic four-view D4 proxy, one width14 ArcJEPA2Net including
predictor params,10 blocks×250=2,500 updates/episode, four discrete loss modes,
15 meta-episodes per RL seed,3 fresh seeds, CPU PyTorch model vs MLP policy
(9 parallel workers; per-run CPU timing), probe reward; verifier replays
evaluation episodes from checkpoints but not meta-training trajectories;
no theorem, language/KV-cache/circuit-sharing/scaled architecture/biological or
broad H10/R11/final-target claim.

## Artifacts

`src/h10d4j_freeze.py`, `src/h10d4j_runner.py`,
`src/h10d4j_archive_manifest.py`, `src/h10d4j_verify.py`,
config `configs/h10_d4_jepa_rl_rule_v2.json`,
`experiments/h10_d4_jepa_rl_rule_v2/`,
`reports/H10_D4_JEPA_RL_RULE_V2.md`.
