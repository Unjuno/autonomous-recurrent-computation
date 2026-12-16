# H10/R11 JEPA-style common-computation-structure v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered minimal JEPA-style study (not ARC-AOS baseline; no architecture
or constraint change to frozen ARC studies). Bounded new learning attempts:
**6** (2 arms × 3 fresh seeds); ledger 1,367 -> **1,373/2,000** (remaining 627).

## Scope

Minimal test of a JEPA-style auxiliary latent-prediction loss for common
computation structure across two views of paired quadratic tasks. Tasks on
input `(u,v)`: A = `0.5(u²+v²)` (symmetric), B = `0.5(u²−v²)` (antisymmetric);
views are `x=(u,v)` and `T(x)=(v,u)`. This is a tiny synthetic MLP proxy, not
ARC, not language, and not a proof of computation-rule sharing.

## Frozen design

- Fresh data seed `2026123500`; model seeds `2026123501..3503`; uniform[-1,1]²
  train/val/test 2048/512/1024; batch64, 5000 updates, Adam lr 0.003, clip1.0,
  CPU single thread; validation every 500.
- Model: shared encoder MLP 2→16→8 (tanh), predictor MLP 8→16→8 (tanh),
  task heads linear 8→1 for A and B; deterministic seeds; parameters recorded.
- Arms (6 runs):
  - `SUPERVISED`: task losses on x and T(x), no JEPA loss.
  - `JEPA_AUX`: same task losses plus `lambda=1.0 × 0.5*[MSE(P(E(x)),
    stopgrad(E(T(x)))) + MSE(P(E(T(x))), stopgrad(E(x)))]`.
- Evaluation on independent test x: task NMSE (train-variance invvar as in ARC
  studies) for A and B, all-output gate NMSE<=0.01; linear CKA between E(x) and
  E(T(x)); JEPA prediction MSE for P(E(x)) vs E(T(x)) (both directions) as
  representation-alignment diagnostics. No test-label training/selection.
- **Verdict:** `H10_JEPA_AUX_SUPPORTED` iff JEPA_AUX final test pass count >=
  SUPERVISED pass count AND JEPA_AUX median mean test NMSE <= SUPERVISED
  median; otherwise `H10_JEPA_AUX_NOT_SUPPORTED`. Report CKA/prediction MSE
  descriptively. No threshold changes after outcomes.

## Limits

Tiny synthetic two-task MLP proxy; three fresh seeds; no ARC baseline, no
language, no shared-circuit/computation-rule proof (latent alignment is not
computation-rule agreement, as R11 stresses); no broad H10/R11 or final-target
claim. Any follow-up must be a new preregistered version within remaining
627/2,000 attempts.

## Artifacts

`src/h10_freeze.py`, `src/h10_jepa_model.py`, `src/h10_runner.py`,
`src/h10_archive_manifest.py`, `src/h10_verify.py`,
config `configs/h10_jepa_v1.json`,
`experiments/h10_jepa_structure_v1/`, `reports/H10_JEPA_STRUCTURE_V1.md`.
