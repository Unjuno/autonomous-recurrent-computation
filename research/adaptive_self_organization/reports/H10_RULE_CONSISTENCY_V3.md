# H10/R11 rule-consistency regularization vs state-aligned JEPA v3 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H10_RULE_CONSISTENCY_V3.md`; experiment: `../experiments/h10_rule_consistency_v3/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdicts:** `H10_RULE_QUALITY_PRESERVED`, `H10_RULE_AGREEMENT_NOT_IMPROVED`, primary `H10_RULE_CONSISTENCY_NOT_SUPPORTED`; verifier PASS 6/6; new attempts 9; ledger 1,769/2000 (remaining 231).

Fresh data seed2026126000, model seeds2026126001–6003; two-view quadratic proxy, ArcJEPA2Net width14 pred_hidden16 horizon6 tau0.99, 5000 updates batch64 lr0.003 CPU single thread; 3 arms×3 seeds=9 runs all `ok`.

| Arm | Test pass | Median test NMSE | Median CKA | Swap equiv. error | Algebraic identity error |
|---|---:|---:|---:|---:|---:|
| SUPERVISED | 3/3 | 0.00012896 | 0.927 | 0.0001993 | 0.0008683 |
| JEPA_EMA | 3/3 | 0.00024117 | **0.9767** | 0.0003801 | 0.0015102 |
| RULE_EQUIV (λ=0.5) | 3/3 | **0.00011287** | 0.865 | 0.0003186 | **0.0005657** |

- Prereg quality criterion: RULE_EQUIV pass3≥SUPERVISED3 and median NMSE .000113≤.000129 → `H10_RULE_QUALITY_PRESERVED`.
- Rule-agreement criterion: requires both swap-equivariance and algebraic-identity medians lower than SUPERVISED; algebraic improved (.000566<.000868) but swap-equivariance worsened (.000319>.000199) → `H10_RULE_AGREEMENT_NOT_IMPROVED` → primary **`H10_RULE_CONSISTENCY_NOT_SUPPORTED`**.
- Nuance: explicit swap-equivariance penalty improved overall task NMSE and the algebraic identity o0·o1=o2² error, but not the cross-view swap-equivariance error itself under this single weight; different rule metrics diverge. JEPA_EMA again raised latent CKA (.977 vs .927) while task NMSE, swap error and algebraic error all worsened, reproducing state-vs-rule dissociation.
- Verifier PASS 6/6: pre-run8 hashes + dataset SHA `b71b04cb20c097bc5ebaa64d9d33fd7235aa941b6de9022ff6bbfdcad92a51c5`; 19-file archive/152,472 bytes full hash; 9-run grid/records; quality/rule/CKA/JEPA replay max diff0; verdict/ledger recomputed. No failure occurred.
- Limits: tiny fixed-phi quadratic two-view proxy, 3 arms×3 seeds, width14, one λ_equiv=0.5, CPU only; output-level rule proxies only, no natural language/KV-cache/circuit-sharing/theorem or broad H10/R11/final-target claim.
