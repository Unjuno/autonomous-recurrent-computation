# H15/R16/R17 multi-architecture scaling pilot v1

Status: **COMPLETE — `H15_MULTIARCH_QUALITY_SUPPORTED`, `H15_MULTIARCH_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`; verifier PASS 6/6.** New learning attempts **12**; ledger **1,397/2000** (remaining 603).

Fresh data seed 2026123900, model seeds 2026123901–3903, polynomial task `[0.5u²,0.5uv,0.5u³]`, horizon6, 6000 updates, batch32, clip1.0, CPU single thread; models ARC_N14 (lr0.001), ARC_N28 (lr0.001), LOOPED_TF_N14_D4 (lr0.003), LOOPED_TF_N28_D8 (lr0.003). Results:
- ARC_N14: val/test 3/3, median test mean 0.0002305, 308 params, MAC 1,176, CPU 3.328 s
- ARC_N28: 3/3, median 0.0001000, 1,008 params, MAC 4,704, CPU 4.125 s
- TF_N14_D4: 0/3, median 0.03232, 241 params, MAC 17,820, CPU 41.328 s
- TF_N28_D8: 2/3, median 0.004036, 849 params, MAC 141,144, CPU 53.891 s
Quality dominance at both widths true; param/MAC efficiency false (ARC params 67/159 larger; MAC much lower). R17 descriptive: ARC N28/N14 median test NMSE ratio 0.4339, TF ratio 0.1249. Verifier PASS 6/6 (9 pre-run hashes+dataset SHA `c7d19520…`, 25-file archive/300,037 bytes, 12 runs, checkpoint quality replay max diff 0.0, verdict/ledger). Limits: one task/2 widths/3 seeds/CPU, old validation-selected LRs, minimal TF backbone; no broad H15/R16/R17/scaling-law claim. Artifacts: [analysis.json](analysis.json), [runs.csv](runs.csv), [h15ma_manifest.json](h15ma_manifest.json), [archive_manifest.csv](archive_manifest.csv), [verification.json](verification.json); prereg `../../preregistration/H15_MULTIARCH_V1.md`; report `../../reports/H15_MULTIARCH_V1.md`.
