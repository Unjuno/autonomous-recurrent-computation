# H03/R09/H06/R05/R12 RL-adaptive plasticity gating for three-task cumulative acquisition v1 — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**21** (7 arms ×3 fresh seeds); prior cumulative ledger2,630 -> **2,651**
(no fixed cap).

## Scope

Prior H03 studies used fixed anomaly-triggered plasticity; prior H06/R05/R12
studies used replay or movement-cost penalties. This v1 asks whether an RL
controller can allocate plasticity per block among **update W and c, W only,
c only, freeze** during sequential A→B→C acquisition of a shared dense ARC
model, compared with four fixed gating policies. It targets selective
consolidation (protect old function by restricting which parameters move)
as a different reuse mechanism. Fresh data/seeds; synthetic proxy only; no
biological plasticity claim, full circuit-level cumulative reuse proof,
language/KV-cache/scaled-architecture or broad H03/R09/H06/R05/R12/final-target
claim.

## Frozen task and model

- Fresh data seed `2026130200`; fresh model/policy seeds `2026130201..0203`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  Shared basis `b=[.5u²,.5v²,.5uv]`; fresh mixers
  TaskA `[[0.95,-0.1,0.2],[0.15,1.0,-0.25],[-0.2,0.3,0.9]]`,
  TaskB `[[0.9,0.35,-0.1],[-0.3,0.85,0.3],[0.2,-0.2,1.05]]`,
  TaskC `[[1.0,0.15,-0.3],[0.25,0.9,0.2],[-0.15,0.35,0.95]]`; targets `b@M` at
  active times `[1,3,5]`. Shared ARC width14 K1 A2 horizon6 task-channel
  input, fixed readout, params W196+C112=308, analytic MAC1176/example.
  Adam lr0.001,batch32,clip1.0, gate all three outputs NMSE≤0.01 per task,
  CPU single thread per run (9 parallel workers; per-run CPU timing). Dataset
  raw SHA256 in pre-run manifest.
- **Training protocol:** Phase1 TaskA **2,500 updates**; Stage2 TaskB
  10 blocks ×200 updates; Stage3 TaskC 10 blocks ×200 updates (total6,500;
  Adam state kept). Per block action0 `W_AND_C` (both gradients), 1 `W_ONLY`
  (c-gradient zeroed), 2 `C_ONLY` (W-gradient zeroed), 3 `FREEZE`
  (both zeroed; Adam still steps).
- Probe state 9-dim `[log1p(qA),log1p(qB),log1p(qC),stage(0/1),block/blocks,
  prev_action_onehot4]`; `J=(qA+qB)/2` in Stage2, `(qA+qB+qC)/3` in Stage3;
  reward `log((J_before+1e-6)/(J_after+1e-6))`. Policy MLP9→32→32→4,
  Adam lr0.003,gamma0.95,entropy0.01,xavier; 50 meta-episodes/seed
  (`meta_seed=seed+100000+ep*101`, RNG `meta_seed+900000`); greedy eval on
  fresh init seed `seed`, RNG `seed+900000`; PPO episodes_per_update5,
  epochs4, clip0.2.
- Arms (7×3=21): fixed `FIXED_ALL`(action0, reference), `FIXED_W_ONLY`(1),
  `FIXED_C_ONLY`(2), `FIXED_FREEZE`(3) run one evaluation episode; RL arms
  `REINFORCE`,`A2C`,`PPO` choose per block and use greedy actions on
  evaluation (policy checkpoints saved).

## Frozen criteria and verdicts

- Final metrics for A,B,C on validation/test: per-output NMSE (gate per
  task), means, combined mean of three test means, task pass count (0–3),
  all-three pass, action sequences, diagnostics (neuron-ablation overlaps
  A-B/A-C/B-C, top4 Jaccards, effective neurons per task, w_l1_mass,
  effective rank).
- Summary per arm over3 seeds: A/B/C test pass counts (max3 each,9),
  all-three pass count (max3), medians A/B/C/combined test means, overlaps,
  effective neurons, params308/MAC1176, CPU.
- For each arm vs `FIXED_ALL`: `retention_improved` iff median A < reference A
  AND median B < reference B AND A pass ≥ AND B pass ≥;
  `acquisition_preserved` iff median C ≤ reference C AND C pass ≥;
  `composite_improved` iff all-three pass count ≥ reference AND median
  combined < reference.
- For each RL arm: `beats_{fixed}` for each of `FIXED_ALL`,`FIXED_W_ONLY`,
  `FIXED_C_ONLY`,`FIXED_FREEZE` iff RL task_test_pass_count ≥ fixed AND
  median combined < fixed. `arm_supported` iff `retention_improved` AND
  `acquisition_preserved` AND `composite_improved` AND beats all four fixed
  baselines. Per-arm verdict `H06_RL_{ARM}_PLASTICITY_GATING_SUPPORTED` iff
  arm_supported else `_NOT_SUPPORTED`; fixed arms verdicts
  `H06_PLASTICITY_FIXED_SUPPORTED`/`_NOT_SUPPORTED` (reference for ALL).
  Overall `H06_RL_PLASTICITY_GATING_SUPPORTED` iff at least one RL arm
  supported else `_NOT_SUPPORTED`. No threshold changes after outcomes.

## Limits

Synthetic shared-basis three-task quadratic proxy, one width14 K1 A2 model308
params, Phase1 2,500 + 20 blocks×200 =6,500 updates, four discrete gating
actions, 50 meta-episodes per RL seed, 3 fresh seeds, CPU/NumPy ARC vs
PyTorch policy, probe-state MDP; verifier replays evaluation episodes and
diagnostics from checkpoints but not meta-training trajectories; single-neuron
ablation proxy only; no biological plasticity validation, full circuit
equivalence or cumulative-capability proof, unknown primitives,
language/KV-cache/scaled architecture or broad H03/R09/H06/R05/R12/final-target
claim.

## Artifacts

`src/h06pg_freeze.py`, `src/h06pg_runner.py`,
`src/h06pg_archive_manifest.py`, `src/h06pg_verify.py`,
config `configs/h06_rl_plasticity_gating_v1.json`,
`experiments/h06_rl_plasticity_gating_v1/`,
`reports/H06_RL_PLASTICITY_GATING_V1.md`.
