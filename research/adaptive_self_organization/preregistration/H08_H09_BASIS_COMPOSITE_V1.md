# H08/H09 basis-composite transfer v1 — preregistration

Status: fixed before any training of this version. Date 2026-12-16 Asia/Tokyo.
New separately preregistered version. Bounded new learning attempts: **9**
(3 Stage-A basis + 3 Stage-B pretrain + 3 Stage-B scratch); ledger
1,328 -> **1,337/2,000** (remaining 663).

## Question and scope

H08/R07 asks about autonomous formation of a computational basis; H09/R08/R12
ask whether acquired basis computations can be reused to build composites and
make later acquisition cheaper. This study is a **narrow hand-specified
curriculum test** of reuse/transfer: it does not show autonomous basis
discovery, because the basis tasks are specified by the experimenter.
H08 autonomous formation therefore remains NOT_VERIFIED by construction.

## Frozen design

- Fresh data seed `2026122900`; fresh model seeds `2026122901..2903`; width 14,
  horizon 6, K1 A2, active outputs 2/4/6, batch 32, Adam lr 0.001, joint norm
  clip 1.0, no early stop. Fresh dataset (uniform[-1,1]^2 raw, 2048/512/2048
  train/val/test) externally stored with raw SHA256 in pre-run manifest.
- Targets: **basis** = `[0.5*u^2, 0.5*v^2, 0.5*u*v]`; **composite** =
  `[0.5*(u^2+v^2), 0.5*(u^2-v^2), 0.5*(u^2+u*v)]` (all quadratic combinations
  of basis primitives).
- For each seed, three records (9 runs):
  1. `stageA_basis`: fresh init, train basis 3,000 updates.
  2. `stageB_pretrain`: initialize W,c from the corresponding Stage-A final
     checkpoint, fresh Adam state and RNG (`seed+800000`), train composite
     3,000 updates; also evaluate basis validation/test after Stage B for
     retention/forgetting context.
  3. `stageB_scratch`: fresh init, fresh Adam state and the **same**
     Stage-B RNG (`seed+800000`), train composite 6,000 updates; record
     composite metrics at update 3,000 (equal Stage-B budget) and 6,000
     (total-budget control 3,000 basis + 3,000 composite).
- Validation evaluated every 500 updates; final test at the run endpoint;
  all-output gate NMSE <= 0.01.

## Frozen decision rule

- Equal Stage-B budget comparison: PRETRAIN composite final (3,000 Stage-B
  updates) vs SCRATCH composite at update 3,000; for each seed compute mean
  test NMSE ratio `pretrain/scratch3000`.
- **H09 verdict** `H09_BASIS_REUSE_SUPPORTED` iff:
  (a) PRETRAIN composite test pass count >= SCRATCH-at-3000 test pass count;
  (b) median paired ratio < 1.0; and (c) at least 2/3 seeds have ratio < 1.0.
  Otherwise `H09_BASIS_REUSE_NOT_SUPPORTED`.
- Report retention (basis test NMSE after Stage B vs at Stage A) and the
  6,000-update total-budget control descriptively.
- **H08 verdict** is fixed as `H08_AUTONOMOUS_BASIS_NOT_VERIFIED` (basis was
  hand-specified; this study cannot verify autonomous basis formation).

## Limits

One width (14), K1 A2, three fresh seeds, hand-specified quadratic basis and
composite families, one CPU/backend. No autonomous basis discovery, no
composite specialization/circuit measure, no language, no Transformer
comparison. Positive transfer would be narrow H09/R08/R12 reuse evidence;
negative/retention costs reported. Any follow-up needs a new preregistered
version within remaining 663/2,000 attempts.

## Artifacts

- `src/h08_freeze.py`, `src/h08_runner.py`, `src/h08_archive_manifest.py`,
  `src/h08_verify.py`, config `configs/h08_basis_composite_v1.json`.
- `experiments/h08_h09_basis_composite_v1/`, report
  `reports/H08_H09_BASIS_COMPOSITE_V1.md`.
