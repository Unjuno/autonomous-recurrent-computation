# H08/R07 autonomous multi-task basis transfer probe v4 — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered bounded replication/follow-up. Bounded new learning attempts
**15** (5 groups ×3 fresh seeds); ledger 1,973 -> **1,988/2,000** (remaining
12).

## Scope and change from v3

Prior v3 found narrow shared-vs-disjoint transfer (`H08_V3_TRANSFER_SUPPORTED`)
but its disjoint Q pretraining control did not fully pass both Q tasks (0/3
seed-level all-task pass), leaving a control-learnability confound. This v4
uses fresh data/model seeds and longer pretraining (10,000 updates instead of
5,000; fine-tune 1,000; scratch total 11,000 capture at 1,000) and adds a
frozen **control-validity requirement**: both shared and disjoint pretraining
must pass both of their tasks in all3 seeds (6/6 task passes) for transfer to
be declared supported. Still a narrow operational multi-task transfer probe;
no unknown primitive discovery, unnamed/independence/equivalence/circuit claim;
broad H08/R07 remains NOT_VERIFIED regardless.

## Frozen design

- Fresh data seed `2026126800`; fresh model seeds `2026126801..6803`; width14,
  horizon6, K1 A2 active outputs [1,3,5], batch32, Adam lr0.001, clip1.0,
  gate0.01, CPU single thread; raw uniform[-1,1]^2 train2048/val512/test2048;
  task-channel input `x[:,2+task_id]=0.5` with fixed readout unchanged.
- Latent primitive sets only for target generation: P quadratic
  `[0.5u²,0.5v²,0.5uv]`; disjoint nonpolynomial Q
  `[0.5sin(πu),0.5|v|,0.5u/(1+v²)]`. Fixed invertible mixers
  `M1=[[1,0,0.5],[0,1,0.5],[0.5,-0.5,1]]`,
  `M2=[[1,0.5,0],[0.5,1,0.5],[0,-0.5,1]]`,
  `M3=[[0.5,1,0],[0,0.5,1],[1,0,0.5]]`. P_task1=M1, P_task2=M2, held-out
  P_task3=M3; Q_task1=M1, Q_task2=M2. No basis targets supplied.
- Five groups ×3 fresh seeds=15 runs:
  1. `shared_pretrain`: 10,000 updates jointly on P_task1+P_task2, averaged
     batch-32 gradients.
  2. `disjoint_pretrain`: same protocol on Q_task1+Q_task2.
  3. `shared_finetune`: init from same-seed shared_pretrain, fresh Adam,
     fine-tune held-out P_task3 for1,000 updates RNG seed+820000 task code2;
     evaluate P_task1/P_task2 retention.
  4. `disjoint_finetune`: same fine-tune from disjoint_pretrain; retain
     Q_task1/Q_task2 evaluation.
  5. `scratch_total`: fresh init, train P_task3 for11,000 updates RNG
     seed+820000, capture at update1,000 and final11,000.
- Validation every500; pre-run manifest hashes prereg/config/scripts/model
  kernel/core/dataset; checkpoints/records external with archive manifest;
  independent verifier replays all15 checkpoints and captured snapshot,
  metrics/hashes/verdicts/ledger.
- **Verdicts (fixed):** S=shared_finetune final P_task3 test mean NMSE, D=
  disjoint_finetune final, C1=scratch_total captured at1,000. Paired ratios
  S/C1 and S/D. Transfer criteria:
  1. shared_finetune final test pass count ≥ scratch-at-1,000 test pass count;
  2. median paired S/C1 <1.0 and at least2/3 seeds <1.0;
  3. median paired S/D <1.0 and at least2/3 seeds <1.0;
  4. shared_finetune final test pass count ≥ disjoint_finetune final pass count.
  Control validity: both `shared_pretrain_task_pass_count` and
  `disjoint_pretrain_task_pass_count` equal6/6 (each seed passes both of its
  two pretraining tasks).
  - `H08_V4_TRANSFER_SUPPORTED` iff transfer criteria1–4 all true AND
    control_valid true.
  - `H08_V4_TRANSFER_NOT_SUPPORTED_CONFOUNDED` iff transfer criteria1–4 all
    true but control_valid false.
  - `H08_V4_TRANSFER_NOT_SUPPORTED` otherwise.
  Report all groups, per-task pretraining pass counts/quality, retention,
  scratch final11,000 descriptive; broad H08/R07 remains NOT_VERIFIED.

## Limits

One width14 K1 A2, two fixed latent primitive sets (quadratic P vs
nonpolynomial Q), two pretraining composites each, one held-out composite,
3 fresh seeds, 10,000+1,000/11,000 updates, CPU only, task-channel input.
No unknown-primitive discovery, unnamed/independence/equivalence/circuit
claim, language or final-target verification. Remaining12/2000 attempts.

## Artifacts

`src/h08d_freeze.py`, `src/h08d_runner.py`,
`src/h08d_archive_manifest.py`, `src/h08d_verify.py`,
config `configs/h08_autonomous_basis_v4.json`,
`experiments/h08_autonomous_basis_v4/`,
`reports/H08_AUTONOMOUS_BASIS_V4.md`.
