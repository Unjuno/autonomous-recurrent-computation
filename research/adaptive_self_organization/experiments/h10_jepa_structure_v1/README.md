# H10/R11 JEPA-style common-computation-structure v1

Status: **COMPLETE — `H10_JEPA_AUX_NOT_SUPPORTED`; verifier PASS 6/6.** New learning attempts **6**; ledger **1,373/2000** (remaining 627).

- [analysis.json](analysis.json), [runs.csv](runs.csv), [h10_manifest.json](h10_manifest.json), [archive_manifest.csv](archive_manifest.csv) (13 files / 165,044 bytes), [verification.json](verification.json)
- Prereg: [`../../preregistration/H10_JEPA_STRUCTURE_V1.md`](../../preregistration/H10_JEPA_STRUCTURE_V1.md)
- Report: [`../../reports/H10_JEPA_STRUCTURE_V1.md`](../../reports/H10_JEPA_STRUCTURE_V1.md)

Minimal MLP proxy (482 params) on quadratic tasks A=0.5(u²+v²), B=0.5(u²−v²), views x=(u,v), T(x)=(v,u), fresh data seed 2026123500, model seeds 2026123501–3503, 5000 updates, batch64, lr0.003, CPU single thread; arms SUPERVISED vs JEPA_AUX (λ=1.0 stop-grad latent prediction both directions). Both arms 0/3 test pass; median test mean NMSE SUPERVISED 0.5023, JEPA_AUX 0.5047; median latent CKA 0.948 vs 0.979; median JEPA prediction MSE 0.153 vs 6.73e-5. JEPA auxiliary improved latent prediction/CKA but not task learning → `H10_JEPA_AUX_NOT_SUPPORTED`. Verifier PASS 6/6 (8 text hashes+dataset SHA `72ddccd9…`, 13-file archive hash, 6 records, checkpoint quality/CKA/prediction replay max diff 0.0, verdict/ledger). Limits: tiny synthetic MLP, 3 seeds, no ARC/language/circuit-sharing proof; latent alignment ≠ computation-rule agreement.
