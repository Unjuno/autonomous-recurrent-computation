# H08/R07 autonomous multi-task basis transfer probe v2 — preregistration

Status: fixed before any training of this version. Date 2026-12-16
Asia/Tokyo. New separately preregistered operational probe. Bounded new
learning attempts **15** (5 training groups × 3 fresh seeds); ledger
1,463 -> **1,478/2,000** (remaining 522).

## Question and scope

H08/R07 asks whether a computational basis forms autonomously (frequently used
operation primitives emerge; number/type/scale unspecified; unnamed primitives;
equivalence/independence/resource analysis). Prior `h08_h09_basis_composite_v1`
used a hand-specified basis Stage A, so H08 was NOT_VERIFIED by construction.
This new probe tests one narrow operational property without hand-specified
basis tasks: does multi-task training on composite examples that share an
unknown latent primitive set produce reusable internal structure that speeds
learning of a held-out composite from the same primitive set, compared with
(i) training from scratch at the same stage budget and (ii) pretraining on
composites from a disjoint primitive set?

It does **not** verify autonomous discovery of unknown primitive count/type/
scale, unnamed operations, independence/equivalence, or circuit-level
specialization; broad H08/R07 remains NOT_VERIFIED even if the narrow transfer
criterion is met. The latent primitive sets are chosen by the experimenter
only to generate training data, never supplied as basis-stage tasks or labels.

## Frozen design

- Fresh data seed `2026124600`; fresh model seeds `2026124601..4603`; width 14,
  horizon 6, K1 A2 anchored spline (`src/model_kernel_v1.py`), active outputs
  at times 2,4,6, batch 32, Adam lr 0.001, joint norm clip 1.0, CPU, all-output
  gate NMSE <= 0.01. Fresh raw uniform[-1,1]^2 train 2048 / validation 512 /
  test 2048; dataset raw SHA256 in pre-run manifest.
- Fixed initial-input embedding for the multi-task probe: `x[:,0]=0.5u`,
  `x[:,1]=0.5v`, and one fixed task channel `x[:,2+task_id]=0.5` (task IDs
  0,1 for pretraining tasks, 2 for held-out composite); dense W, learned
  activation-shape c and fixed readout `(h[12]-h[13])/sqrt(2)` unchanged; no
  attention/router/learned readout.
- Latent primitive sets (used only to generate composite targets):
  - **P (shared/quadratic)**: `[0.5u², 0.5v², 0.5uv]`.
  - **Q (disjoint/cubic)**: `[0.5u³, 0.5v³, 0.5uv²]`.
  Composite task targets are `basis(raw) @ M_task` with fixed 3×3 invertible
  coefficient matrices:
  - M1 = [[1,0,0.5],[0,1,0.5],[0.5,-0.5,1]]
  - M2 = [[1,0.5,0],[0.5,1,0.5],[0,-0.5,1]]
  - M3 = [[0.5,1,0],[0,0.5,1],[1,0,0.5]]
  P tasks: P_task1 (M1), P_task2 (M2), P_task3 (M3, held-out for transfer).
  Q tasks: Q_task1 (M1), Q_task2 (M2). No basis-function targets are used.
- Five groups × 3 seeds = 15 runs, recorded separately:
  1. `shared_pretrain` (3): fresh init, 3000 updates on P_task1+P_task2 jointly
     (each update computes a batch-32 gradient for each task, averages the two
     task gradients, one Adam step; task codes 0/1); save final checkpoint.
  2. `disjoint_pretrain` (3): identical protocol on Q_task1+Q_task2.
  3. `shared_finetune` (3): initialize W,c from same-seed `shared_pretrain`
     checkpoint, fresh Adam state, train held-out P_task3 for 1000 updates with
     fixed RNG `seed+820000` (task code 2); also evaluate P_task1/P_task2
     retention after fine-tuning.
  4. `disjoint_finetune` (3): same fine-tuning on P_task3 from same-seed
     `disjoint_pretrain` checkpoint, same RNG `seed+820000`, and evaluate
     Q_task1/Q_task2 retention.
  5. `scratch_total` (3): fresh init, train P_task3 for 4000 updates with RNG
     `seed+820000`; capture P_task3 validation/test metrics at update 1000
     (equal fine-tune stage budget) and final metrics at update 4000 (equal
     total budget 3000 pretrain + 1000 fine-tune). Save checkpoints/snapshots
     externally and hash in archive manifest.
- Validation recorded every 500 updates; final test at run endpoint.
- Independent verifier replays final metrics (and captured update-1000 metrics
  for scratch) from checkpoints, checks archive hashes/record grid/ledger, and
  recomputes summaries/verdict.

## Frozen decision rule

Let S = shared_finetune final P_task3 test mean NMSE, D = disjoint_finetune
final, C1 = scratch_total captured at update 1000, C4000 = scratch_total final.
Per seed paired ratios: `S/C1` and `S/D`.

**Probe verdict** `H08_MULTITASK_BASIS_TRANSFER_SUPPORTED` iff all:
1. shared_finetune final P_task3 test pass count >= scratch_total-at-1000 test
   pass count;
2. median paired `S/C1 < 1.0` and at least 2/3 seeds have `S/C1 < 1.0`;
3. median paired `S/D < 1.0` and at least 2/3 seeds have `S/D < 1.0`;
4. shared_finetune final P_task3 test pass count >= disjoint_finetune final
   test pass count.
Otherwise `H08_MULTITASK_BASIS_TRANSFER_NOT_SUPPORTED`. Report pretrain task
quality, retention/forgetting, scratch final 4000 total-budget metrics and all
failures. Broad H08/R07 remains `NOT_VERIFIED` in either case.

## Limits

One width (14), K1 A2, two fixed latent primitive sets, two pretraining
composites, one held-out composite, three fresh seeds, one CPU/backend, small
budgets (3000+1000/4000). Task-conditioned input channels are a study-specific
extension for multi-task input; `arc/core.py` unchanged. No claim about
unknown primitive discovery, unnamed primitives, basis independence/
equivalence, circuit-level basis/specialization, language, or final targets.
Remaining 522/2000 attempts.

## Artifacts

`src/h08b_freeze.py`, `src/h08b_runner.py`, `src/h08b_archive_manifest.py`,
`src/h08b_verify.py`, config `configs/h08_autonomous_basis_v2.json`,
`experiments/h08_autonomous_basis_v2/`,
`reports/H08_AUTONOMOUS_BASIS_V2.md`.
