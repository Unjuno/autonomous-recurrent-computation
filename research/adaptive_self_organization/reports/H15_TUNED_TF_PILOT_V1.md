# H15/R16 tuned Looped-Transformer baseline pilot v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg:
[`../preregistration/H15_TUNED_TF_BASELINE_V1.md`](../preregistration/H15_TUNED_TF_BASELINE_V1.md);
experiment: [`../experiments/h15_tuned_tf_pilot_v1/README.md`](../experiments/h15_tuned_tf_pilot_v1/README.md);
ledger: [`../HYPOTHESIS_LEDGER.md`](../HYPOTHESIS_LEDGER.md).

## Verdict

**COMPLETE — verifier v2 PASS 6/6; new learning attempts 9; ledger 1,364/2000 (remaining 636).**
Predeclared result **`H15_TUNED_ARC_PARAM_EFFICIENT_NOT_SUPPORTED`**. On a fresh polynomial task, ARC_N14 passed test 3/3 (median final mean test NMSE 0.0002554) while both minimal Looped-Transformer LR settings failed 0/3; validation selected TF lr0.003 (median test 0.011586). ARC again failed the parameter-efficiency criterion because ARC has 308 params vs TF 241.

## Results

| Model | Val pass | Test pass | Median test mean NMSE | Params | Est. MAC/ex | Median CPU s |
|---|---:|---:|---:|---:|---:|---:|
| ARC_N14 | 3/3 | **3/3** | **0.0002554** | 308 | 1,176 | 3.391 |
| LOOPED_TF_N14_D4_LR001 | 0/3 | 0/3 | 0.0298055 | 241 | 17,820 | 41.031 |
| LOOPED_TF_N14_D4_LR003 (selected by val) | 0/3 | 0/3 | 0.0115862 | **241** | 17,820 | 40.453 |

- Selection: highest val pass, then lower median val mean NMSE, then config order → LR003 selected.
- Criteria: ARC pass≥TF true; ARC test median≤TF true; ARC params≤TF false (308>241) → NOT_SUPPORTED.
- Verification `h15_tuned_verify_v2.py` PASS 6/6: pre-run manifest 9 text hashes + dataset SHA256 `537f1a3e…`; 19-file archive full hash; 9-run grid; ARC/TF checkpoint quality replay max diff 0.0; analysis/selection/verdict/ledger recomputation.
- Preserved failures: `attempt1_error.txt` (config-path typo, no training), `attempt2_error.txt` (sort-key list.index crash after all 9 records; analysis/CSV reconstructed from completed records without retraining), `attempt3_verify_error.txt` (same sort bug in verifier; v2 fixes only sort ordering). Original frozen scripts unchanged.
- Limits: one synthetic task, 3 seeds, 6,000 updates, two TF LR values on minimal untuned D4 backbone; CPU timing NumPy-vs-PyTorch confounded; no architecture/depth tuning, Mamba/RWKV/RNN, language, GPU/FLOP matching or broad H15/R16 superiority claim. Remaining learning budget 636/2000.
