# R12 cumulative circuit-level reuse with pretrained dense core, rehearsal scheduling and neuron-ablation diagnostics v3

Status: **COMPLETE — overall `R12_CUMULATIVE_CIRCUIT_REUSE_V3_NOT_SUPPORTED`. Pretraining P1/P2 accelerated P3 acquisition when trained current-only (median first-gate500 vs scratch1250) but catastrophically forgot P1/P2 (old pass0/6); joint rehearsal preserved P1/P2 (6/6) and showed strong causal neuron-profile overlap with P3 (.823, top4 Jaccard .467) but did not reduce P3 acquisition cost (median first-gate2500>1250, P3 pass2/3 vs3/3). No arm satisfied acquisition-cost reduction + retention + circuit-overlap simultaneously. RL policies collapsed mostly to fixed equal-joint/weighted schedules. Independent verifier PASS 6/6 with full evaluation + diagnostics replay max diff0.** New learning attempts **18** (6 arms ×3 fresh seeds); cumulative ledger **2,336** under user-authorized no-fixed-cap phase.

Fresh data seed `2026128700`, model/policy seeds `2026128701–8703`. Raw uniform[-1,1]^2 split train2048/probe512/validation512/test2048. Shared basis `b=[0.5u²,0.5v²,0.5uv]`; fresh mixers P1/P2/P3 as frozen; targets active times `[1,3,5]`. Shared ARC width14 K1 A2 horizon6 task-channel input P1/P2/P3 channels, fixed readout, params308=W196+C112, analytic MAC1176/example; Adam lr.001,batch32,clip1,gate all3 outputs NMSE≤.01 per task, CPU single thread per run (9 parallel workers). Non-scratch arms pretrain P1+P2 jointly for5,000 updates; Stage2 acquires P3 for12 blocks×250=3,000 updates (actions0 current-only P3,1 equal-joint P1/P2/P3,2 current-weighted P3). Scratch trains P3 current-only3,000 updates. 50 meta-episodes per RL seed; greedy held-out eval. 18 runs all `ok`, no failures.

## Results (medians over 3 seeds)

| Arm | P3 first-gate median (gated/cens) | P3 test pass | Old P1/P2 pass (/6) | All3 pass (/3) | P1 test mean | P2 test mean | P3 test mean | Combined test mean | Profile overlap P3-old | Top4 Jaccard P3-old | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SCRATCH_P3 | 1250 (3/0) | 3/3 | 0/6 | 0/3 | 5.77598 | 3.11992 | 0.001145 | 2.96568 | 0.383 | 0.071 | 4.58 |
| PRETRAIN_CURRENT | **500** (3/0) | 3/3 | 0/6 | 0/3 | 4.71154 | 2.24890 | **0.000584** | 2.32038 | 0.455 | 0.333 | 18.83 |
| PRETRAIN_EQUAL_JOINT | 2500 (2/1) | 2/3 | **6/6** | 2/3 | 0.002818 | 0.002286 | 0.005192 | 0.003432 | **0.823** | **0.467** | 27.19 |
| REINFORCE | 2000 (2/1) | 2/3 | 5/6 | 1/3 | 0.004974 | 0.003186 | 0.002692 | 0.003617 | **0.833** | 0.371 | 978.36 |
| A2C | 2500 (2/1) | 2/3 | **6/6** | 2/3 | 0.002818 | 0.002286 | 0.005192 | 0.003432 | **0.823** | **0.467** | 1020.20 |
| PPO | 2500 (2/1) | 2/3 | **6/6** | 2/3 | 0.002818 | 0.002286 | 0.005192 | 0.003432 | **0.821** | **0.467** | 991.34 |

- **Frozen criteria (non-scratch arms vs scratch):** acquisition_cost_reduced iff median first-gate <1250 and P3 pass count≥3/3; old_tasks_retained iff P1+P2 pass6/6; circuit_reuse_evidence iff median profile overlap≥0.5 AND top4 Jaccard≥0.25.
  - PRETRAIN_CURRENT: acquisition true (500<1250, P3 3/3), old retention false (0/6), circuit false (overlap .455<.5) → NOT_SUPPORTED.
  - PRETRAIN_EQUAL_JOINT: acquisition false (2500>1250, P3 2/3), old retention true (6/6), circuit true (.823/.467) → NOT_SUPPORTED.
  - REINFORCE: acquisition false (2000>1250, P3 2/3), old retention false (5/6), circuit true (.833/.371) → NOT_SUPPORTED.
  - A2C: acquisition false, old retention true, circuit true → NOT_SUPPORTED.
  - PPO: acquisition false, old retention true, circuit true → NOT_SUPPORTED.
  - Overall `R12_CUMULATIVE_CIRCUIT_REUSE_V3_NOT_SUPPORTED`.
- **Diagnostics:** P1/P2 profile overlap .815 (equal joint) vs .383 in unshared scratch/current; effective neurons P3 ~9.7 shared vs10.26 current; wiring L1 ~.234 all trained models; CKA not measured here. P3 first-gate seed values: scratch1750/1250/1000; current750/500/250; equal joint3001/2500/1500 (one censored); RL mostly fixed schedules (`A2C all1`; `PPO all1/all1/all2`; `REINFORCE [1,2×11]/[2×12]/[1,2×11]`). RL CPU ~980–1020s vs baselines4–27s (~40–200×), no efficiency claim.
- **Interpretation:** pretraining enables faster P3 acquisition only when old tasks are abandoned (catastrophic forgetting); rehearsal preserves old tasks and induces high causal neuron-profile overlap with P3, but slows P3 gating and fails one P3 seed, so no simultaneous cumulative-reuse victory under frozen criteria. Single-neuron ablation proxy only; no multi-neuron lesion/full circuit equivalence/economic movement cost. Broad R12/H08/R07/H06/final targets NOT_VERIFIED.

## Verification and limits

Independent verifier `r12v3_verify.py`: **PASS 6/6**. Pre-run manifest8 text hashes+dataset SHA256 `74a24307b57c21a5bb2a9bb377bae02812f8871370bc9c234757590aba8b29a9`; archive46 files / 671,698 bytes full hashes(data1,records18,model checkpoints18,policy checkpoints9);18-run grid all `ok`; verifier replays all18 full evaluation episodes from saved model/policy checkpoints including Phase1 pretrain + Stage2 actions + P3 validation gates + final metrics + neuron-ablation diagnostics, matches checkpoints/probe traces/diagnostics max diff0; params, summary, criteria, verdicts and ledger(18 new,prior2318,cumulative2336) recomputed. Limits: synthetic shared-basis P1/P2 pretrain plus P3 acquisition quadratic proxy, one width14 K1 A2 model308 params, pretrain5000+Stage2 12×250=3000 updates, three scheduling modes,50 meta-episodes per RL seed,3 fresh seeds, CPU/NumPy ARC vs PyTorch policy (9 parallel workers; per-run CPU timing); verifier replays evaluation episodes and diagnostics only, not meta-training trajectories. No multi-neuron lesion, full circuit equivalence, biological validation or build/transport/economic movement cost; broad R12/H08/R07/H06/final-target claim remains NOT_VERIFIED.
