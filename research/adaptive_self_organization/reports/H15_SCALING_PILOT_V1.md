# H15/R16/R17 scaling pilot v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg:
[`../preregistration/H15_SCALING_PILOT_V1.md`](../preregistration/H15_SCALING_PILOT_V1.md);
experiment: [`../experiments/h15_scaling_pilot_v1/README.md`](../experiments/h15_scaling_pilot_v1/README.md);
ledger: [`../HYPOTHESIS_LEDGER.md`](../HYPOTHESIS_LEDGER.md).

## Verdict

**COMPLETE — verifier PASS 6/6; new learning attempts 9; ledger 1,352/2000 (remaining 648).**
Predeclared result **`H15_SCALING_ARC_PARAM_EFFICIENT_NOT_SUPPORTED`**. On a fresh polynomial task with three fresh seeds, ARC_N14, ARC_N28 and minimal LOOPED_TF_N28_D8 all passed the test gate 3/3. ARC achieved much lower test NMSE (N28 median 0.0002888 vs TF 0.0024726), but the parameter-efficiency criterion failed: ARC_N28 has 1,008 trainable parameters vs 849 for LOOPED_TF_N28_D8.

## Results

| Model | Test pass | Median test mean NMSE | Params | Est. MAC/ex | Median CPU s |
|---|---:|---:|---:|---:|---:|
| ARC_N14 | 3/3 | 0.0002487 | 308 | 1,176 | 3.297 |
| ARC_N28 | 3/3 | 0.0002888 | 1,008 | 4,704 | 4.016 |
| LOOPED_TF_N28_D8 | 3/3 | 0.0024726 | **849** | 141,144 | 52.922 |

- Criteria: ARC_N28 pass≥TF true; NMSE≤TF true; params≤TF false (1008 > 849) → NOT_SUPPORTED.
- ARC width scaling (N14→N28, descriptive only): params ×3.273, analytic MAC/ex ×4, median test mean NMSE ×1.161 (slightly worse), median CPU ×1.218. No scaling-law conclusion from one task/3 seeds.
- Verifier `src/h15_scaling_verify.py` PASS 6/6: pre-run manifest 9 text hashes + dataset SHA256 `537ac98b…`; 19-file archive full hash; 9-run grid; ARC/TF checkpoint quality replay max diff 0.0; analysis/verdict/ledger recomputation.
- Limits: one synthetic task, three fresh seeds, 6,000 updates, CPU single thread, minimal untuned Looped TF; CPU timing NumPy-vs-PyTorch confounded; no Mamba/RWKV/RNN, no tuning, no language, no broad H15/R16 superiority or R17 scaling-law/final-target claim. Remaining learning budget 648/2000.
