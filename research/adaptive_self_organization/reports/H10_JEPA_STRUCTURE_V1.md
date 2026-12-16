# H10/R11 JEPA-style common-computation-structure v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: [`../preregistration/H10_JEPA_STRUCTURE_V1.md`](../preregistration/H10_JEPA_STRUCTURE_V1.md);
experiment: [`../experiments/h10_jepa_structure_v1/README.md`](../experiments/h10_jepa_structure_v1/README.md);
ledger: [`../HYPOTHESIS_LEDGER.md`](../HYPOTHESIS_LEDGER.md).

## Verdict

**COMPLETE — verifier PASS 6/6; new learning attempts 6; ledger 1,373/2000 (remaining 627).**
Predeclared outcome **`H10_JEPA_AUX_NOT_SUPPORTED`**.

## Results

Fresh data seed 2026123500, model seeds 2026123501–3503; tiny MLP encoder 2→16→8 + predictor 8→16→8 + heads A/B, 482 params; tasks A=0.5(u²+v²), B=0.5(u²−v²); views x and T(x)=(v,u); 5000 updates, batch64, Adam lr0.003, CPU single thread; λ=1.0 stop-grad latent prediction.

| Arm | Test pass | Median test mean NMSE | Median latent CKA | Median JEPA pred MSE |
|---|---:|---:|---:|---:|
| SUPERVISED | 0/3 | 0.5023 | 0.948 | 0.1530 |
| JEPA_AUX | 0/3 | 0.5047 | 0.979 | 6.73e-5 |

JEPA_AUX reduced latent prediction error by >2000× and slightly raised latent CKA, but both arms failed task learning (NMSE ~0.5, gate 0.01); verdict `H10_JEPA_AUX_SUPPORTED` criterion failed. This illustrates R11's warning: representation alignment/CKA is not computation-rule/task learning.

## Verification and limits

Verifier `h10_verify.py` PASS 6/6: pre-run manifest 8 text hashes + dataset SHA `72ddccd9…`; 13-file archive / 165,044 bytes full hash; 6-run grid; checkpoint quality, CKA and prediction-MSE replay max diff 0.0; analysis/verdict/ledger recomputation. Limits: tiny synthetic two-task MLP proxy, 3 fresh seeds, no ARC baseline, no language, no shared-circuit/computation-rule proof; no broad H10/R11 or final-target claim. Remaining learning budget 627/2000.
