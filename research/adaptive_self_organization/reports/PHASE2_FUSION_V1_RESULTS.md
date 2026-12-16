# ARC-AOS Phase 2 fusion v1 — frozen result report

Date: 2026-12-16 (Asia/Tokyo). Preregistration:
[`../preregistration/PHASE2_FUSION_V1.md`](../preregistration/PHASE2_FUSION_V1.md);
config: [`../configs/phase2_fusion_v1.json`](../configs/phase2_fusion_v1.json);
pre-run freeze: [`../experiments/phase_02_fusion_v1/phase2_manifest.json`](../experiments/phase_02_fusion_v1/phase2_manifest.json);
experiment index: [`../experiments/phase_02_fusion_v1/README.md`](../experiments/phase_02_fusion_v1/README.md).

## 1. Verdict

**Phase 2 fusion v1 full protocol: PASS at all three frozen stages** —
exploration gate PASS (4/5 arms eligible, selected `CAUSAL`), fresh 8-seed
confirmation PASS (selected arm 32/32 held-out test successes), fresh 20-seed
major confirmation PASS (80/80 held-out test successes). Independent final
verifier v2: **PASS 17/17**. New learning attempts: **744**; cumulative ledger
**1,244/2000**.

The demonstrated effect is narrow: post-training tying of 56 per-neuron
activation-shape coefficient rows to 28 shared prototypes, followed by a fixed
2,000-update joint fine-tune, preserved all three outputs of all four tested
task families and at least 95% of each old output's variance while halving the
trainable activation-shape coefficients. Shape-based, causal-profile-based,
combined and uninformed resource-only pairing all passed; the identity/no-merge
control passed all quality checks but not the resource gate. The result is
**implementation-, width-, prototype-budget-, task- and backend-specific**. It
does not establish that specialized circuits formed, that causal grouping was
necessary or superior, that information moved between circuits, that compute
was reused, that inference or training is faster, or that Phase 3 is
authorized.

## 2. What was frozen before launch

The study is a new separately preregistered version with its own plan, config,
code, manifest, archive and run counter. Frozen before any new task-learning
run (`phase2_manifest.json`, 25 text files + 3 datasets + 2 pre-run check
files):

- Base: A2 adaptive anchored compact cubic spline, 8 coefficients per neuron,
  width 56, trained 6,000 updates from scratch with the frozen K1 kernel.
- Fusion: five arms (`NONE`, `SHAPE`, `CAUSAL`, `RESOURCE`, `COMBINED`) starting
  from the identical base final `W` and coefficient rows, fresh Adam state,
  free joint training of `W` and prototypes for a fixed 2,000 updates.
- Prototype budget: K=56 for `NONE`, K=28 for the other four arms (50% fewer
  trainable shape coefficients).
- Tasks: four frozen families — polynomial, nonpolynomial, recurrent, mixed —
  each with three active outputs at internal times 2/4/6 and 2,048/512/2,048
  train/validation/test rows.
- Gates: each task NMSE <= 0.01; each old-output retention NMSE <= 0.05 (>=95%
  variance retained); activation-shape reduction >= 0.30. A run succeeds only
  when status is `ok`, all 2,000 updates completed, and all three conditions
  hold on the evaluated split.
- Decision rules: exploration selects the eligible arm with the smallest worst
  validation retention NMSE, then worst validation task NMSE, then fixed arm
  order; confirmation requires >=7/8 per family and >=28/32 total on held-out
  test; major requires >=18/20 per family and >=72/80 total. No threshold, seed,
  family or arm was changed after outcomes.

Architecture constraints were unchanged: dense asymmetric self-connected `W`,
one-shot input, synchronous updates, fixed readout `(h[12]-h[13])/sqrt(2)`, no
attention/router/inference gates, no learned readout, no hidden targets, no
input reinjection, no `W` mask or sparsity. Fusion ties activation rows only.

## 3. Exploration (72 runs, seeds 2026122401–2403)

All 72 runs completed `ok` (12 base + 60 fusion). Four of five arms were
eligible; `NONE` was ineligible only because its shape reduction is 0%.

| Arm | Validation successes | Worst val retention NMSE | Worst val task NMSE | Eligible | Rank |
|---|---:|---:|---:|---|---:|
| NONE | 0/12 | 0.002120 | 0.001764 | no (resource) | — |
| SHAPE | 12/12 | 0.004510 | 0.003629 | yes | 4 |
| CAUSAL | 12/12 | **0.003114** | **0.002664** | yes | **1** |
| RESOURCE | 12/12 | 0.003380 | 0.002660 | yes | 2 |
| COMBINED | 12/12 | 0.003956 | 0.003111 | yes | 3 |

The frozen ranking selected **`CAUSAL`**. `NONE`'s quality and retention were
inside the gates; its failure is purely the resource condition, as intended by
the control design.

## 4. Fresh 8-seed confirmation (192 runs, seeds 2026122501–2508)

All 192 runs `ok` (32 base + 160 fusion). Selected `CAUSAL` passed **32/32**
held-out test seed-family runs, 8/8 in each family. Worst test task NMSE
0.001534; worst test retention NMSE 0.019528.

| Arm | Test successes | By family (poly/nonpoly/rec/mixed) | Worst test task NMSE | Worst test retention NMSE |
|---|---:|---|---:|---:|
| NONE | 0/32 | 0/0/0/0 | 0.004337 | 0.017270 |
| SHAPE | 32/32 | 8/8/8/8 | 0.001838 | 0.020648 |
| CAUSAL | **32/32** | 8/8/8/8 | 0.001534 | 0.019528 |
| RESOURCE | 32/32 | 8/8/8/8 | 0.002730 | 0.020397 |
| COMBINED | 32/32 | 8/8/8/8 | 0.002714 | 0.018765 |

Base quality: 32/32 records `ok` and complete; 31/32 passed the final
validation gate and 31/32 the final test gate. One `mixed` base
(`base_N56_mixed_s2026122502`) finished 6,000 updates but missed the final
output-3 gate (test NMSE 0.0241). Its dependent fusion runs still passed; the
base record and all dependent outcomes are preserved. Base quality is recorded
but is not used to drop seeds, as preregistered.

## 5. Fresh 20-seed major confirmation (480 runs, seeds 2026122601–2620)

All 480 runs `ok` (80 base + 400 fusion). Selected `CAUSAL` passed **80/80**
held-out test seed-family runs, 20/20 in each family. Worst test task NMSE
0.004745; worst test retention NMSE 0.013085. The independent analyzer and
verifier recomputed the same decision: PASS.

| Arm | Test successes | By family (poly/nonpoly/rec/mixed) | Worst test task NMSE | Worst test retention NMSE |
|---|---:|---|---:|---:|
| NONE | 0/80 | 0/0/0/0 | 0.005588 | 0.012264 |
| SHAPE | 80/80 | 20/20/20/20 | 0.005811 | 0.010398 |
| CAUSAL | **80/80** | 20/20/20/20 | 0.004745 | 0.013085 |
| RESOURCE | 79/80 | 20/20/20/19 | 0.011734 | 0.011374 |
| COMBINED | 80/80 | 20/20/20/20 | 0.005560 | 0.018690 |

Failures and near-misses retained:

- `RESOURCE` `mixed` seed `s2026122614` failed the task gate on output 3:
  test NMSE 0.011734 (> 0.01), retention NMSE 0.0110. This is the only
  non-`NONE` fusion failure in the major stage.
- Two `mixed` base models finished 6,000 updates but missed a final base gate:
  `s2026122613` (validation and test output-3 NMSE 0.0122/0.0125) and
  `s2026122619` (test output-3 NMSE 0.0100, just above 0.01). Both remain valid
  base records under the preregistered base-validity rule (status `ok`, 6,000
  updates), and their dependent fusion runs are included and reported.
- `NONE` again succeeded 0/80 only on the resource condition; its task and
  retention NMSEs were inside the gates.

Median per-run cost (context only): base 5.867 s process CPU / 5.956 s wall for
6,000 updates; fusion 2.219 s CPU / 2.274 s wall for 2,000 updates. These are
different update budgets and different amounts of work, so the numbers are not
a speedup comparison. The resource result is storage/parameter accounting, not
runtime.

## 6. Resource accounting and what the PASS means

`NONE` stores 56x8 = 448 trainable activation-shape coefficients. Each K=28 arm
stores 28x8 = 224, a 50% reduction, and 1,848 vs 3,584 stored
activation-metadata bytes (48.4% reduction, including 56 assignment bytes).
Total trainable W+shape parameters fall from 3,584 to 3,360 (6.25%). The 30%
gate is met by every K=28 arm and by no `NONE` run.

Three honest observations constrain interpretation:

1. **Grouping was not necessary for this test.** Shape, causal, combined and
   uninformed resource-only pairing all preserved the four task families in
   confirmation; in major only one resource-only `mixed` seed failed. The data
   do not show a causal-grouping advantage over shape or arbitrary pairing.
2. **Prototype tying is not evidence of circuit formation.** The 28 prototypes
   are tied activation-shape rows inside one dense shared `W`. No neuron,
   subnetwork or path was shown to perform a separable function, and no
   information-routing or circuit-sharing measure was taken.
3. **No functional-reuse claim follows.** Preserving the old output under
   parameter tying is an old-function retention result, not evidence that
   shared computation was reused for a new function. The retention metric is
   output agreement with the pre-fusion model, normalized by its training
   output variance.

The PASS therefore supports a bounded statement: for width-56 A2 K1 base
models on the four frozen synthetic families, fixed K=28 activation-shape
prototype tying plus 2,000 joint fine-tune updates preserved task quality and
old outputs under the preregistered gates, with a real 50% reduction in
activation-shape coefficients. It does not support broader efficiency,
specialization, sharing or architecture-superiority claims.

## 7. Verification

- Pre-run prototype verification passed **5/5** at zero learning: identity
  equals the frozen K1 kernel exactly; tied expansion matches dense evaluation
  to 8.3e-17; finite-difference gradient errors < 3.4e-11; permutation
  equivariance exact; zero-origin and validation guards pass. The earlier 4/5
  version is preserved as `proto_verification_v1_fail.json`.
- The frozen v1 verifier `src/phase2_verify.py` FAILed at confirmation only
  because it read a nonexistent `final_val_task_nmse` field for `NONE`.
  Preserved as `verification_v1_fail.json` / `.csv`. `src/phase2_verify_v2.py`
  changes only that field name to the actual `final_val_nmse`; nothing else was
  relaxed.
- Final `verification.json` / `verification.csv`: **PASS 17/17**, covering
  manifest hashes, frozen dataset regeneration, fresh-seed disjointness, prior
  v1/diagnostic/kernel-v1 invariance, the complete 744-record grid, 2,356
  checkpoint replays with 1e-12 metric tolerance, independent reconstruction of
  assignments/prototypes/clusters, resource accounting, stage-decision
  recomputation, external archive manifest integrity and the learning ledger
  (500 prior + 744 new = 1,244/2000).
- External archive `~/ARC_Library/ARC_AOS_phase2_fusion_v1`: 3,106 files,
  153,380,197 bytes (3 datasets, 744 records, 2,356 checkpoints, 3 environment
  JSONs), hashed in `archive_manifest.csv`. Complete checkpoints remain
  external; GitHub publishes code, hashes, aggregates and verification.

Totals: process CPU sum 2,136.90 s (225.12 exploration + 541.70 confirmation +
1,370.08 major); sum per-run wall 2,183.69 s. Elapsed wall spans 77.8 s
(exploration, 3 workers), 554.4 s (confirmation, 1 worker), 1,400.5 s (major,
1 worker).

## 8. Limits and non-claims

- One width (56), one prototype budget (K=28), one base method (A2), one kernel
  (K1), four finite synthetic task families, FP64 NumPy CPU, one machine.
- Selection in exploration is based on validation only; confirmation and major
  use fresh seeds and held-out test, but the same four task families and data
  generator family were used at all stages. This is not a new natural-language
  or broad-domain result.
- The resource reduction is parameter/storage accounting. No per-inference
  wall-clock, MAC, memory-bandwidth or energy reduction was demonstrated, and
  the fusion fine-tuning itself costs 2,000 joint updates per arm.
- `NONE` is a control that cannot pass by construction; its 0% rate does not
  indicate a quality failure.
- The single `RESOURCE` major failure and the three base-gate misses are
  retained; no seed, family, arm or threshold was removed or relaxed.
- No hidden-state supervision, attention, routing, gating, learned readout,
  input reinjection or `W` sparsity was introduced. The result is not evidence
  for or against those mechanisms.
- The PASS does **not** authorize Phase 3, does not rescue Phase 1 v1, and does
  not alter the diagnostic-v1 verdict or kernel-v1's implementation-specific
  status. Any wider prototype grid, other K, other width, GPU backend, natural
  language task or circuit-sharing study must be a new separately preregistered
  version with fresh seeds, its own bounded run counter and independent
  verification.

## 9. Relation to the working hypotheses

This pilot gives direct operational evidence for a narrow part of the
aggregation question: redundant per-neuron activation-shape parameters can be
merged to half as many shared rows and recovered by short joint fine-tuning on
the tested tasks. It does **not** verify hypotheses about specialized-circuit
formation, information-movement cost, basis composition, reward-driven path
optimization or architecture superiority; those remain untested by this study
and are tracked separately (see `research/adaptive_self_organization/HYPOTHESIS_LEDGER.md`).

## 10. Reproduction

```powershell
python research\adaptive_self_organization\src\phase2_analyze.py --stage explore
python research\adaptive_self_organization\src\phase2_analyze.py --stage confirm
python research\adaptive_self_organization\src\phase2_analyze.py --stage major
python research\adaptive_self_organization\src\phase2_archive_manifest.py
python research\adaptive_self_organization\src\phase2_verify_v2.py
```

Do not rerun training into the existing archive; use a new archive for an
intentional replication. Frozen sources in `phase2_manifest.json` must not be
edited. Any fix must be a new versioned file, with the failing artifact
preserved.
