# R12/H08/R07/H06 cumulative circuit-level reuse with pretrained dense recurrent core, rehearsal scheduling and neuron-ablation diagnostics v3 — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**18** (6 arms ×3 fresh seeds); prior cumulative ledger2,318 -> **2,336**
(no fixed cap).

## Scope

Prior R12 v1/v2 were zero-learning reanalyses of H08/H06 checkpoints; prior
learning proxies did not jointly establish acquisition-cost reduction, old-task
retention and causal circuit overlap for a newly acquired function. This v3
tests cumulative reuse on a shared dense ARC core: after joint pretraining on
P1/P2, a fresh composite task P3 is acquired while RL or fixed rehearsal
schedules adaptation; we measure P3 acquisition speed vs scratch, retention of
P1/P2, and neuron-ablation circuit profiles for P1/P2/P3. Synthetic quadratic
proxy only; no proof of full circuit equivalence, arbitrary function discovery,
economic movement/build cost or broad R12/H08/R07/H06/final-target claim.

## Frozen task and model

- Fresh data seed `2026128700`; fresh model/policy seeds `2026128701..8703`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  Shared basis `b=[0.5u²,0.5v²,0.5uv]`; fresh full-rank mixers
  P1 `[[1.0,0.1,-0.15],[-0.2,1.0,0.3],[0.25,-0.3,1.0]]`,
  P2 `[[0.9,0.3,0.1],[-0.3,1.0,0.25],[0.15,0.25,1.05]]`,
  P3 `[[0.85,-0.2,0.4],[0.3,0.95,-0.25],[0.35,0.2,1.0]]`; targets `b@M` at
  active times `[1,3,5]`. Shared ARC model width14 K1 A2 horizon6 with
  task-channel input x[0]=.5u,x[1]=.5v,x[2+task_id]=.5 (P1=0,P2=1,P3=2),
  fixed readout, params W196+C112=308, analytic MAC1176/example. Adam
  lr0.001,batch32,clip1.0,gate all three outputs NMSE≤0.01 per task, CPU
  single thread per run (9 parallel workers; per-run CPU timing). Dataset raw
  SHA256 in pre-run manifest.
- **Protocol:** For non-scratch arms Phase1 jointly pretrains P1+P2 for
  **5,000 updates** (equal average of per-task gradients). Then Stage2 acquires
  P3 for **12 blocks ×250 updates =3,000 updates**: actions0=P3 current-only
  gradient,1=equal-joint average over P1,P2,P3 gradients,2=current-weighted
  joint (P3 weight2, P1/P2 weight1 normalized). `SCRATCH_P3` has no Phase1 and
  trains P3 current-only for3,000 updates; `PRETRAIN_CURRENT` uses action0;
  `PRETRAIN_EQUAL_JOINT` uses action1; RL arms REINFORCE/A2C/PPO choose per
  block. Probe state7 `[log1p(q1),log1p(q2),log1p(q3),block/blocks,
  prev_action_onehot3]` on probe split; reward log reduction of
  `J=(q1+q2+q3)/3`. RL meta-training 50 episodes/seed (each episode starts
  fresh and repeats Phase1 5,000 fixed plus Stage2 policy rollout), init seed
  `meta_seed=seed+100000+ep*101`, RNG `meta_seed+900000`; greedy eval on fresh
  init seed `seed`, RNG `seed+900000`. Policy MLP7→32→32→3, Adam lr0.003,
  gamma0.95, entropy0.01, xavier; PPO episodes_per_update5,epochs4,clip0.2.
- P3 validation gate evaluated at every block boundary (including block0
  after pretrain); `first_gate_value` = first block index×250 passing all
  three P3 validation outputs≤0.01, censored value3001 if never. Final
  validation/test metrics for all P1/P2/P3.
- **Causal circuit diagnostics** at final weights on validation512 inputs per
  task: per hidden neuron j=0..11, ablate state neuron j to zero at every
  recurrence step (copy of frozen kernel forward intervention), compute
  validation NMSE change mean over three outputs; normalized positive impact
  profiles over12 neurons; `profile_overlap_P3_vs_P12` = mean over P1,P2 of
  sum_j min(p3_j,p_old_j); `top4_jaccard_P3_vs_P12` = mean Jaccard of top4
  profiles; also P1-vs-P2 diagnostic, effective neurons (entropy effective
  count of mean positive impacts), w_l1_mass, effective rank W.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: median/censored first-gate value, gated/
  censored counts, P3 final test pass count, `preexisting_test_pass_count`
  (P1+P2 test pass count across3 seeds max6), all-three pass count, medians
  of P1/P2/P3/combined test means, median profile overlap, top4 Jaccard,
  effective neurons, w_l1_mass, action sequences by seed, params308/MAC1176,
  median CPU.
- For each non-scratch arm vs `SCRATCH_P3`:
  - `acquisition_cost_reduced` true iff arm median first_gate_value <
    `SCRATCH_P3` median first_gate_value AND arm P3 final test pass count ≥
    `SCRATCH_P3` P3 final test pass count;
  - `old_tasks_retained` true iff `preexisting_test_pass_count == 6` (both P1
    and P2 pass test gate on all3 seeds);
  - `circuit_reuse_evidence` true iff median `profile_overlap_P3_vs_P12 ≥
    0.5` AND median `top4_jaccard_P3_vs_P12 ≥ 0.25`;
  - `arm_supported` iff all three true. Per-arm verdict
    `R12_{ARM}_CUMULATIVE_REUSE_SUPPORTED` iff arm_supported else
    `_NOT_SUPPORTED`; overall
    `R12_CUMULATIVE_CIRCUIT_REUSE_V3_SUPPORTED` iff at least one non-scratch
    arm supported else `_NOT_SUPPORTED`. `SCRATCH_P3` is reference only.
  No post-hoc threshold changes.

## Limits

Synthetic shared-basis two-pretrain/one-new quadratic proxy, one width14
K1 A2 model308 params, pretrain5,000 + Stage2 12×250=3,000 updates, three
discrete scheduling modes,50 meta-episodes per RL seed,3 fresh seeds, CPU
NumPy ARC vs PyTorch policy; neuron ablation is single-neuron validation-input
intervention proxy only, no multi-neuron lesion, full circuit equivalence,
biological validation or build/transport/economic movement cost; verifier
replays evaluation episodes and diagnostics from saved policy/model
checkpoints but does not re-run meta-training trajectories; broad
R12/H08/R07/H06/final-target claim remains NOT_VERIFIED.

## Artifacts

`src/r12v3_freeze.py`, `src/r12v3_runner.py`,
`src/r12v3_archive_manifest.py`, `src/r12v3_verify.py`,
config `configs/r12_cumulative_circuit_reuse_v3.json`,
`experiments/r12_cumulative_circuit_reuse_v3/`,
`reports/R12_CUMULATIVE_CIRCUIT_REUSE_V3.md`.
