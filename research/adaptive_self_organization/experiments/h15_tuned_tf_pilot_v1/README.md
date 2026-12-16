# H15/R16 tuned Looped-Transformer baseline pilot v1

Status: **COMPLETE — verdict `H15_TUNED_ARC_PARAM_EFFICIENT_NOT_SUPPORTED`; verifier v2 PASS 6/6.** New learning attempts **9**; ledger **1,364/2000** (remaining 636).

- [analysis.json](analysis.json), [runs.csv](runs.csv), [h15_tuned_manifest.json](h15_tuned_manifest.json), [archive_manifest.csv](archive_manifest.csv) (19 files / 260,353 bytes), [verification.json](verification.json), [attempt1_error.txt](attempt1_error.txt), [attempt2_error.txt](attempt2_error.txt), [attempt3_verify_error.txt](attempt3_verify_error.txt)
- Prereg: [`../../preregistration/H15_TUNED_TF_BASELINE_V1.md`](../../preregistration/H15_TUNED_TF_BASELINE_V1.md)
- Report: [`../../reports/H15_TUNED_TF_PILOT_V1.md`](../../reports/H15_TUNED_TF_PILOT_V1.md)

Fresh data seed 2026123300, model seeds 2026123301–3303, polynomial task, 6000 updates, CPU single thread. Models: ARC_N14 (lr0.001), minimal Looped TF N14-D4 with lr0.001 and lr0.003 (both 241 params). TF chosen by validation only; selected `LOOPED_TF_N14_D4_LR003` (best validation median). Test: ARC_N14 3/3 pass median 0.0002554 (308 params, MAC 1,176, CPU 3.391 s); LR001 TF 0/3 median 0.029806; selected LR003 TF 0/3 median 0.011586 (MAC 17,820, CPU 40.453 s). Criteria: ARC pass≥TF true, NMSE≤TF true, params≤TF false (308>241) → `H15_TUNED_ARC_PARAM_EFFICIENT_NOT_SUPPORTED`. Failures preserved: config-path typo (no training), tf_names.sort/index crash after all records (finish helper from 9 records), verifier same sort bug fixed in v2; frozen scripts unchanged. Limits: one task, 3 seeds, 2 LR values only, minimal untuned D4 backbone, CPU timing NumPy-vs-PyTorch confounded; no broad H15/R16 superiority claim.
