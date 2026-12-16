# H15/R16 ARC vs GRU baseline pilot v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H15_GRU_BASELINE_V1.md`; experiment: `../experiments/h15_gru_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H15_RNN_ARC_QUALITY_SUPPORTED`; `H15_RNN_ARC_PARAM_EFFICIENCY_NOT_SUPPORTED`; verifier PASS 6/6; new attempts 9; ledger 1,406/2000 (remaining 594).

Fresh data seed 2026124000, model seeds 2026124001–4003, task [0.5u²,0.5uv,0.5u³], 6000 updates, CPU single thread. ARC_N14 3/3 pass, median test mean 0.0004336, 308 params, MAC 1,176, CPU 3.375 s; ARC_N28 3/3, 0.0000884, 1008 params, 4704, 4.109 s; GRU_H8 3/3, 0.0004725, 297 params, 1467, 11.156 s. Quality supported; param efficiency NOT_SUPPORTED (ARC 308>297) though MAC lower/CPU faster (implementation-confounded). Verifier PASS 6/6 (pre-run 9 hashes+dataset SHA `579c904f…`, 19-file archive/252,790 bytes, 9 runs, checkpoint replay max diff 0.0, verdict/ledger). Limits: one task/3 seeds/one small untuned GRU/CPU; no Mamba/RWKV/Transformer/language/GPU/FLOP match or broad H15/R16/R17/final-target claim.
