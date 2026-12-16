# H10/R11 ARC-style JEPA EMA/VICReg proxy v2 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H10_ARC_JEPA_V2.md`; experiment: `../experiments/h10_arc_jepa_v2/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdicts:** `H10_ARC_JEPA_EMA_NOT_SUPPORTED`, `H10_ARC_JEPA_EMA_VICREG_NOT_SUPPORTED`, primary `H10_ARC_JEPA_EMA_VICREG_NOT_SUPPORTED`; verifier PASS 6/6; new attempts 9; ledger 1,499/2000 (remaining 501).

Fresh data seed 2026124800, model seeds 2026124801–4803; uniform[-1,1]² train2048/val512/test1024; paired views `(u,v)` and `(v,u)`, local targets `[0.5u²,0.5v²,0.5uv]`; fixed-phi dense recurrent W14×14 (196 params), fixed readout `(h[12]-h[13])/sqrt(2)` at steps2/4/6, aux predictor 14→16→14 tanh (478 params), EMA target buffer τ=0.99; 5000 updates, batch64, Adam lr0.003, clip1.0, CPU single thread; 3 arms ×3 seeds=9 runs all `ok`.

| Arm | Test pass | Median test mean NMSE | Median CKA | Median JEPA pred MSE | Median CPU s |
|---|---:|---:|---:|---:|---:|
| SUPERVISED | 3/3 | **9.669e-5** | 0.594 | 0.05216 | 23.031 |
| JEPA_EMA (λ=0.1) | 3/3 | 1.465e-4 | **0.968** | **2.05e-4** | 41.094 |
| JEPA_EMA_VICREG (μ_var=.05, μ_cov=.01) | 0/3 | 0.01704 | 0.900 | 0.02589 | 43.453 |

- Prereg criteria compare each JEPA arm to SUPERVISED: JEPA_EMA test pass 3≥3 but median NMSE 1.465e-4 > 9.669e-5 → NOT_SUPPORTED; JEPA_EMA_VICREG pass 0<3 and median 0.01704 > 9.669e-5 → NOT_SUPPORTED; primary (JEPA_EMA_VICREG) NOT_SUPPORTED; any_variant_supported false.
- JEPA_EMA strongly improved latent alignment (CKA 0.594→0.968) and predictive MSE (~254× lower), replicating v1's pattern of better alignment without downstream task gain. Adding VICReg variance/covariance regularization destabilized optimization (all 3 seeds fail gate, NMSE ~0.014–0.020; CKA/predMSE still improved over supervised but much worse than JEPA_EMA).
- Verifier PASS 6/6: pre-run 8 hashes + dataset SHA `a2bb24441897aedce61de61e8ba5f3e2f05009d6446bda3b1d4de670081914bc`; 19-file archive/151,481 bytes full hash; 9-run grid/records; checkpoint quality/CKA/JEPA-pred replay max abs diff 0 (≤1e-6); analysis/verdict/ledger recomputed. No script/verifier failure occurred.
- Limits: tiny fixed-phi quadratic two-view proxy, 3 fresh seeds, width14 only, one EMA/VICReg hyperparameter setting, CPU only; no kernel-v1 spline, language, vocabulary, KV-cache baseline, capacity bound, circuit sharing or broad H10/R11/final-target claim. Latent alignment/CKA is not computation-rule proof. Negative result does not rule out other JEPA objectives/architectures.
