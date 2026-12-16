# H15/R16 ARC vs standard Transformer baseline pilot v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H15_TRANSFORMER_BASELINE_V1.md`; experiment: `../experiments/h15_transformer_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H15_TRANSFORMER_ARC_QUALITY_SUPPORTED`; `H15_TRANSFORMER_ARC_PARAM_EFFICIENCY_SUPPORTED`; verifier v2 PASS 6/6; new attempts 6; ledger 1,412/2000 (remaining 588).

Fresh data seed 2026124100, model seeds 2026124101–4103; task [0.5u²,0.5uv,0.5u³], 6000 updates, CPU single thread. ARC_N14: 3/3 pass, median test mean 0.0001865, 308 params, MAC 1,176, CPU 3.281 s. TRANSFORMER_1L_D8: 0/3, median 0.92777, 633 params, MAC 3,336, CPU 13.750 s. Quality and param/MAC efficiency criteria met. Verifier v2 PASS 6/6 (pre-run 9 hashes+dataset SHA `71f0b545…`, 13-file archive/232,752 bytes, 6 runs, TF replay max diff 7.75e-8 within 1e-6 tolerance, verdict/ledger); v1 copy-threshold fail preserved. Limits: one task/3 seeds/one small untuned Transformer layer/CPU; no Looped TF/Mamba/RWKV/language/GPU/FLOP matching or broad H15/R16/R17/final-target claim.
