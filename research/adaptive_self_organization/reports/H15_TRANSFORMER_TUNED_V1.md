# H15/R16 tuned Transformer LR baseline pilot v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H15_TRANSFORMER_TUNED_V1.md`; experiment: `../experiments/h15_transformer_tuned_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H15_TF_TUNED_ARC_QUALITY_SUPPORTED`, `H15_TF_TUNED_ARC_PARAM_EFFICIENCY_SUPPORTED`; verifier PASS 6/6; new attempts 12; ledger 1,424/2000 (remaining 576).

Fresh data seed 2026124200, model seeds 2026124201–4203; task [0.5u²,0.5uv,0.5u³], 6000 updates, CPU single thread. ARC_N14: 3/3 pass, median test mean 0.0001772, 308 params, MAC 1,176, CPU 3.266 s. Minimal Transformer LR grid (1 encoder layer d8 nhead2 ff16, 633 params, MAC 3,336): LRs 0.0001/0.0003/0.001 all 0/3 pass, medians 0.92196/0.92132/0.92111; validation selected LR0010 (lowest val median). Quality and param/MAC efficiency supported vs selected TF. Verifier PASS 6/6 (pre-run 9 hashes+dataset SHA `a5da52f8…`, 25-file archive/312,081 bytes, 12 runs, TF replay max diff 8.55e-8 within 1e-6, verdict/ledger). Limits: one task/3 seeds/LR grid only on one small untuned Transformer layer/CPU; no Looped TF/Mamba/RWKV/RNN/language/GPU/FLOP matching or broad H15/R16/R17/final-target claim.
