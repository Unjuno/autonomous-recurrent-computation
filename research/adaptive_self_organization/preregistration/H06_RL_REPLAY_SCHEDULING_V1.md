# H06/R05/H08/R07/R12 RL-adaptive experience-replay scheduling for three-task cumulative acquisition v1 — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**18** (6 arms ×3 fresh seeds); prior cumulative ledger2,498 -> **2,516**
(no fixed cap).

## Scope

Prior gradient-mixture rehearsal (`h06_rl_rehearsal_scheduling_v1`) and
movement-cost scheduling both failed to jointly retain old tasks and acquire
new ones. This v1 tests a different reuse mechanism: **experience replay of
stored old-task minibatches** during sequential A→B→C acquisition, with an RL
controller choosing per block how many old-task replay minibatches to mix
(0–3, round-robin over old tasks). Fresh data/seeds; synthetic proxy only; no
full circuit-level cumulative-capability proof, memory-buffer economics,
language/KV-cache/scaled-architecture, biological or broad H06/R05/H08/R07/R12/
final-target claim.

## Frozen task and model

- Fresh data seed `2026129400`; fresh model/policy seeds `2026129401..9403`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  Shared basis `b=[.5u²,.5v²,.5uv]`; fresh mixers
  TaskA `[[0.9,0.25,-0.15],[-0.15,1.0,0.3],[0.2,-0.2,0.95]]`,
  TaskB `[[1.0,-0.25,0.2],[0.35,0.9,0.15],[-0.1,0.25,1.05]]`,
  TaskC `[[0.85,0.3,0.25],[-0.2,0.95,-0.35],[0.15,0.2,1.0]]`; targets `b@M` at
  active times `[1,3,5]`. Shared ARC width14 K1 A2 horizon6 task-channel input
  (A=0,B=1,C=2), fixed readout, params W196+C112=308, analytic MAC1176/example.
  Adam lr0.001,batch32,clip1.0, gate all three outputs NMSE≤0.01 per task,
  CPU single thread per run (9 parallel workers; per-run CPU timing). Dataset
  raw SHA256 in pre-run manifest.
- **Training protocol:** Phase1 TaskA **2,000 updates**; Phase2 TaskB
  **2,000 updates**; Phase3 TaskC **2,000 updates** (10 blocks ×200 updates per
  stage, total6,000; Adam state kept). In stages2/3 each block chooses replay
  count `r∈{0,1,2,3}`; every update draws one current-task minibatch and `r`
  replay minibatches round-robin over old tasks (`[A]` in stage2, `[A,B]` in
  stage3), then applies the average gradient
  `(g_current + Σ g_replay)/(1+r)`. Actions are exactly `r`.
- Probe state 10-dim `[log1p(qA),log1p(qB),log1p(qC),stage(0/1),block/blocks,
  prev_action_onehot4]` on probe split; `J=(qA+qB)/2` in stage2 and
  `(qA+qB+qC)/3` in stage3; reward `log((J_before+1e-6)/(J_after+1e-6))`.
  Policy MLP10→32→32→4 Tanh actor+critic, Adam lr0.003, gamma0.95,
  entropy0.01, xavier init; 50 meta-episodes/seed, fresh init
  `meta_seed=seed+100000+ep*101`, RNG `meta_seed+900000`; greedy eval on
  fresh init seed `seed`, RNG `seed+900000`. PPO episodes_per_update5,
  epochs4, clip0.2.
- Arms (6×3=18): `NO_REPLAY` (r0 always), `FIXED_ONE` (r1), `FIXED_THREE`
  (r3) run one evaluation episode; `REINFORCE`,`A2C`,`PPO` choose r per
  block during stages2/3 and use greedy actions on evaluation.

## Frozen criteria and verdicts

- Final metrics for A,B,C on validation/test: per-output NMSE (gate per
  task), task means, combined mean of three test means, task pass count per
  run (0–3), all-three pass, action sequences (20 stage decisions), diagnostics
  (neuron-ablation profile overlaps A-B,A-C,B-C, top4 Jaccards, effective
  neurons per task, w_l1_mass, effective rank).
- Summary per arm over3 seeds: A/B/C test pass counts (max3 each,9 total),
  all-three pass count (max3), medians of A/B/C/combined test means,
  overlaps, effective neurons, params308/MAC1176, CPU.
- For each arm vs `NO_REPLAY`: `retention_improved` iff median A < NO_REPLAY A
  AND median B < NO_REPLAY B AND A pass count ≥ AND B pass count ≥;
  `acquisition_preserved` iff median C ≤ NO_REPLAY C AND C pass count ≥.
- For each RL arm: `beats_{fixed}` for each of `NO_REPLAY`,`FIXED_ONE`,
  `FIXED_THREE` iff RL task_test_pass_count ≥ fixed AND median combined test
  mean < fixed. `arm_supported` iff `retention_improved` AND
  `acquisition_preserved` AND beats all three fixed baselines. Per-arm verdict
  `H06_RL_{ARM}_REPLAY_SCHEDULING_SUPPORTED` iff arm_supported else
  `_NOT_SUPPORTED`; overall
  `H06_RL_REPLAY_SCHEDULING_SUPPORTED` iff at least one RL arm supported else
  `_NOT_SUPPORTED`. No threshold changes after outcomes.

## Limits

Synthetic shared-basis three-task quadratic proxy, one width14 K1 A2 model308
params, 3 stages ×10 blocks ×200 updates =6,000 updates, replay counts0–3,
50 meta-episodes per RL seed,3 fresh seeds, CPU/NumPy ARC vs PyTorch policy,
probe-state MDP; verifier replays evaluation episodes and diagnostics from
checkpoints but does not re-run meta-training trajectories; stored-data replay
assumed free (no memory/transport economics); single-neuron ablation proxy
only; no full circuit equivalence or cumulative-capability proof, unknown
primitives, language/KV-cache/scaled architecture, biological validation or
broad H06/R05/H08/R07/R12/final-target claim.

## Artifacts

`src/h06rpl_freeze.py`, `src/h06rpl_runner.py`,
`src/h06rpl_archive_manifest.py`, `src/h06rpl_verify.py`,
config `configs/h06_rl_replay_scheduling_v1.json`,
`experiments/h06_rl_replay_scheduling_v1/`,
`reports/H06_RL_REPLAY_SCHEDULING_V1.md`.
