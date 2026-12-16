# H10/R11 ARC-style JEPA latent-prediction v1

Status: **COMPLETE — `H10_ARC_JEPA_NOT_SUPPORTED`; verifier PASS 6/6.** New learning attempts **6**; ledger **1,379/2000** (remaining 621).

- [analysis.json](analysis.json), [runs.csv](runs.csv), [h10_arc_manifest.json](h10_arc_manifest.json), [archive_manifest.csv](archive_manifest.csv) (13 files / 112,687 bytes), [verification.json](verification.json), [attempt1_error.txt](attempt1_error.txt)
- Prereg: [`../../preregistration/H10_ARC_JEPA_V1.md`](../../preregistration/H10_ARC_JEPA_V1.md); Report: [`../../reports/H10_ARC_JEPA_V1.md`](../../reports/H10_ARC_JEPA_V1.md)

Fixed-phi dense recurrent ARC-style model (W 14×14, fixed readout, 196 params + aux predictor 478), tasks `[0.5u²,0.5v²,0.5uv]` on paired views (u,v)/(v,u); fresh data seed 2026123600, model seeds 2026123601–3603, 5000 updates, batch64, lr0.003, CPU single thread. Attempt1 stopped before training calling missing `forward` instead of `forward_raw` (preserved); frozen v1 scripts unchanged, v2 runner fixed only that call. SUPERVISED 3/3 test pass, median mean NMSE 0.0001103, CKA 0.539, JEPA pred MSE 0.0528; JEPA_AUX 3/3, 0.0002413, CKA 0.962, pred MSE 0.0020. JEPA latent alignment improved but task NMSE worsened; prereg criterion failed → `H10_ARC_JEPA_NOT_SUPPORTED`. Verifier PASS 6/6 (8 text hashes+dataset SHA `5523bde0…`, 13-file archive hash, 6 records, checkpoint quality/CKA/pred replay max diff 0.0, verdict/ledger).
