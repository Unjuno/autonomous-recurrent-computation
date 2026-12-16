# H08/H09 basis-composite transfer v1 — preregistered curriculum study

Status: **COMPLETE — H09 `H09_BASIS_REUSE_SUPPORTED` (narrow hand-specified
curriculum); H08 `H08_AUTONOMOUS_BASIS_NOT_VERIFIED`; verifier PASS 6/6.**
New learning attempts **9**; cumulative ledger **1,337/2000** (remaining 663).

- [analysis.json](analysis.json), [runs.csv](runs.csv), [h08_manifest.json](h08_manifest.json), [archive_manifest.csv](archive_manifest.csv) (19 files / 345,769 bytes), [verification.json](verification.json)
- Prereg: [`../../preregistration/H08_H09_BASIS_COMPOSITE_V1.md`](../../preregistration/H08_H09_BASIS_COMPOSITE_V1.md)
- Report: [`../../reports/H08_H09_BASIS_COMPOSITE_V1.md`](../../reports/H08_H09_BASIS_COMPOSITE_V1.md)

## Design

Width 14, K1 A2, fresh data seed 2026122900, fresh model seeds 2026122901–2903. Hand-specified basis targets `[0.5u²,0.5v²,0.5uv]`; composite targets `[0.5(u²+v²),0.5(u²−v²),0.5(u²+uv)]`. For each seed: Stage A basis 3000 updates; Stage B PRETRAIN composite 3000 updates from Stage-A checkpoint; Stage B SCRATCH composite 6000 updates (same Stage-B RNG), recording metrics at 3000 and 6000. 9 runs total.

## Results

| Arm | Test pass | Median composite test mean NMSE |
|---|---:|---:|
| Stage A basis (3000 updates) | 3/3 | 0.000471 |
| Stage B PRETRAIN (3000 updates after basis) | 3/3 | **0.000683** |
| Stage B SCRATCH at 3000 updates | 3/3 | 0.002757 |
| Stage B SCRATCH at 6000 updates | 3/3 | 0.000724 |

- Paired PRETRAIN/SCRATCH-at-3000 test NMSE ratio: median **0.210** (range 0.176–0.615), 3/3 <1 → **H09_BASIS_REUSE_SUPPORTED** (narrow hand-specified transfer).
- **Forgetting:** basis retention test NMSE after Stage B median **3.689** vs 0.000471 at Stage A (basis function lost under composite fine-tuning).
- **Total-budget caveat:** PRETRAIN (3,000 basis + 3,000 composite = 6,000 updates) median 0.000683 vs SCRATCH 6,000 updates 0.000724 — essentially no total-budget advantage.
- **H08:** `H08_AUTONOMOUS_BASIS_NOT_VERIFIED` by design (basis hand-specified; no autonomous basis discovery).

## Verification/limits

Verifier PASS 6/6: dataset/checkpoint hashes, 19-file archive, 9-run grid, final/retention/captured-update quality replay max diff 0.0, verdict/ledger recompute. One width/K1 A2/3 seeds/CPU; no autonomous basis, circuit-level composite specialization, language or final-target claim.
