# H08/R07 autonomous multi-task basis transfer probe v3 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered operational probe. Bounded new learning attempts **15** (5
training groups × 3 fresh seeds); ledger 1,736 -> **1,751/2,000** (remaining
249).

## Scope

Prior `h08_autonomous_basis_v2` used quadratic P vs cubic Q latent bases with
3000-update pretraining; Q pretraining failed its own tasks and total-budget
scratch beat shared pretraining. This v3 tests a matched-learnability disjoint
control and longer pretraining: quadratic P vs nonpolynomial Q basis (known
single-task learnability in prior studies), pretrain 5000 multi-task updates,
fine-tune held-out P composite 1000 updates, scratch total 6000 capture at
1000/6000. Narrow operational multi-task transfer probe only; no unknown
primitive count/type/scale discovery, unnamed primitives,
independence/equivalence or circuit-level claim; broad H08/R07 remains
NOT_VERIFIED regardless of outcome.

## Frozen design

- Fresh data seed `2026125800`; fresh model seeds `2026125801..5803`; width14,
  horizon6, K1 A2 anchored spline active outputs2/4/6, batch32, Adam lr0.001,
  clip1.0, gate0.01, CPU single thread; raw uniform[-1,1]^2 train2048/val512/
  test2048; task-channel input extension `x[:,2+task_id]=0.5` (fixed readout
  `(h[12]-h[13])/sqrt(2)` unchanged; no attention/router/learned output head).
- Latent primitive sets used only to generate composite target data:
  - P quadratic: `[0.5u²,0.5v²,0.5uv]`.
  - Q disjoint nonpolynomial: `[0.5 sin(πu), 0.5|v|, 0.5u/(1+v²)]`.
  Fixed invertible matrices M1=[[1,0,0.5],[0,1,0.5],[0.5,-0.5,1]],
  M2=[[1,0.5,0],[0.5,1,0.5],[0,-0.5,1]],
  M3=[[0.5,1,0],[0,0.5,1],[1,0,0.5]]. P tasks P_task1=M1, P_task2=M2, held-out
  P_task3=M3; Q tasks Q_task1=M1, Q_task2=M2. No basis-function targets are
  supplied.
- Five groups ×3 seeds=15 runs (all fresh):
  1. `shared_pretrain` (3): 5000 updates jointly on P_task1+P_task2, each
     update averages batch-32 task gradients.
  2. `disjoint_pretrain` (3): identical protocol on Q_task1+Q_task2.
  3. `shared_finetune` (3): init from same-seed shared_pretrain, fresh Adam,
     train held-out P_task3 for 1000 updates RNG seed+820000 task code2;
     evaluate P_task1/P_task2 retention.
  4. `disjoint_finetune` (3): same fine-tuning from disjoint_pretrain; retain
     Q_task1/Q_task2 evaluation.
  5. `scratch_total` (3): fresh init, train P_task3 for 6000 updates RNG
     seed+820000, capture at update1000 and final6000.
- Validation every500; pre-run manifest hashes prereg/config/scripts/dataset;
  checkpoints/records external with archive manifest; independent verifier
  replays all metrics/hashes/verdicts/ledger.
- **Verdicts (fixed):** S=shared_finetune final P_task3 test mean NMSE, D=
  disjoint_finetune final, C1=scratch_total captured at1000. Paired ratios
  S/C1 and S/D. `H08_V3_TRANSFER_SUPPORTED` iff:
  1. shared_finetune final test pass count >= scratch-at-1000 test pass count;
  2. median paired S/C1 <1.0 and at least2/3 seeds <1.0;
  3. median paired S/D <1.0 and at least2/3 seeds <1.0;
  4. shared_finetune final test pass count >= disjoint_finetune final pass
     count; else `H08_V3_TRANSFER_NOT_SUPPORTED`. Report all groups, per-task
     pretrain quality, retention, scratch final6000 descriptive; broad H08/R07
     remains NOT_VERIFIED either way.

## Limits

One width14 K1 A2, two fixed latent primitive sets (quadratic P vs
nonpolynomial Q), two pretraining composites each, one held-out composite,
3 fresh seeds, 5000+1000/6000 updates, CPU only, task-channel input extension.
No unknown-primitive discovery, unnamed/independence/equivalence/circuit
claim, language or final-target verification. Remaining 249/2000 attempts.

## Artifacts

`src/h08c_freeze.py`, `src/h08c_runner.py`, `src/h08c_archive_manifest.py`,
`src/h08c_verify.py`, config `configs/h08_autonomous_basis_v3.json`,
`experiments/h08_autonomous_basis_v3/`,
`reports/H08_AUTONOMOUS_BASIS_V3.md`.
