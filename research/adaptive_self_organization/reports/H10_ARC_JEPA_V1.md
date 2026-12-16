# H10/R11 ARC-style JEPA latent-prediction v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: [`../preregistration/H10_ARC_JEPA_V1.md`](../preregistration/H10_ARC_JEPA_V1.md);
experiment: [`../experiments/h10_arc_jepa_v1/README.md`](../experiments/h10_arc_jepa_v1/README.md);
ledger: [`../HYPOTHESIS_LEDGER.md`](../HYPOTHESIS_LEDGER.md).

**Verdict:** `H10_ARC_JEPA_NOT_SUPPORTED`; verifier PASS 6/6; new learning attempts 6; ledger 1,379/2000 (remaining 621).

Fresh data seed 2026123600, model seeds 2026123601–3603; ARC-style dense recurrence W 14×14, fixed bounded phi, fixed readout, tasks [0.5u²,0.5v²,0.5uv] on views x=(u,v), T(x)=(v,u); 5000 updates, batch64, lr0.003, CPU single thread; arms SUPERVISED vs JEPA_AUX (λ=1.0 stop-grad latent predictor 14→16→14).
SUPERVISED: test pass 3/3, median mean NMSE 0.0001103, CKA 0.539, pred MSE 0.0528. JEPA_AUX: 3/3, median 0.0002413, CKA 0.962, pred MSE 0.0020. JEPA大打改善 latent alignment/prediction but worsened task NMSE; criterion failed → NOT_SUPPORTED. Attempt1 failed before training due missing forward method (`attempt1_error.txt`); frozen v1 unchanged, v2 runner fixes only call. Verifier PASS 6/6 (pre-run 8 text hashes+dataset SHA `5523bde0…`, archive 13 files/112,687 bytes, 6-run grid, checkpoint quality/CKA/pred replay max diff 0.0, verdict/ledger). Limits: tiny fixed-phi quadratic proxy, 3 seeds, no kernel spline/language/KV/circuit-sharing/final-target claim. Remaining 621/2000.
