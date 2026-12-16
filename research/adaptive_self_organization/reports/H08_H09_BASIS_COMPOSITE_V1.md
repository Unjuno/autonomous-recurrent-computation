# H08/H09 basis-composite transfer v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg:
[`../preregistration/H08_H09_BASIS_COMPOSITE_V1.md`](../preregistration/H08_H09_BASIS_COMPOSITE_V1.md);
experiment: [`../experiments/h08_h09_basis_composite_v1/README.md`](../experiments/h08_h09_basis_composite_v1/README.md);
ledger: [`../HYPOTHESIS_LEDGER.md`](../HYPOTHESIS_LEDGER.md).

## Verdict

**COMPLETE — verifier PASS 6/6; new learning attempts 9; ledger 1,337/2000 (remaining 663).**

- **H09/R08/R12 narrow reuse:** `H09_BASIS_REUSE_SUPPORTED`. Hand-specified basis pretraining (3,000 updates on basis `[0.5u²,0.5v²,0.5uv]`) followed by 3,000 composite updates gave 3/3 test pass and median composite test mean NMSE **0.000683**, vs 3/3 pass and **0.002757** for SCRATCH at the equal 3,000-update budget; paired ratio median **0.210** (3/3 seeds <1).
- **Forgetting:** basis test retention after Stage B median **3.689** vs 0.000471 at Stage A — the original basis function was severely lost.
- **Total-budget control:** PRETRAIN total 6,000 updates (3,000 basis + 3,000 composite) median 0.000683 vs SCRATCH 6,000 composite updates median 0.000724; essentially no gain at equal total updates.
- **H08/R07:** `H08_AUTONOMOUS_BASIS_NOT_VERIFIED` by construction: the basis is hand-specified, not autonomously discovered. No claim of autonomous basis formation, composite circuit specialization or cumulative compute capital beyond this narrow quadratic-curriculum proxy.

## Verifier

`src/h08_verify.py` PASS 6/6: pre-run hash manifest + dataset SHA256 `255a8065…`; archive manifest 19 files / 345,769 bytes full hash; 9-run grid/records; checkpoint quality/retention/captured-3000 replay max diff 0.0; analysis/verdict/ledger recomputation.

## Limits

One width 14, K1 A2, three fresh seeds, hand-specified quadratic basis/composite tasks, one CPU/backend. Positive transfer is narrow and accompanied by severe forgetting and no equal-total-update benefit; negative/positive outcomes do not verify autonomous basis discovery, circuit-level sharing, language, Transformer superiority or final targets. Remaining learning budget 663/2000.
