# H15/R16/R17 tuned 2-layer Transformer multi-task pilot v1

Status: **COMPLETE — `H15_TUNED_TF2L_ARC_QUALITY_NOT_SUPPORTED`, `H15_TUNED_TF2L_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`; verifier PASS 6/6.** New learning attempts **36**; ledger **1,661/2000** (remaining 339).

Fresh data seed 2026125500, model seeds 2026125501–5503; polynomial/nonpolynomial tasks, raw2048/512/2048, horizon6, 6000 updates, batch32, CPU single thread. Six configs×2 tasks×3 seeds=36 runs all `ok`: ARC_N14/N28 (K1 A2 lr0.001; params308/1008, MAC1176/4704); Transformer2LBaseline 2 layers d16/nhead2/ff32 GELU pre-LN, dropout0, learned linear embedding2→16 + learned positional embedding length6, scalar head at steps2/4/6 (params4609, analytic MAC24,816) with LR {0.0001,0.0003,0.001,0.003}. Validation-only selection picked LR0030 for polynomial, LR0010 for nonpolynomial (prior 1-layer d8 no-positional baselines were permutation-identical across repeated tokens and structurally unable to emit 3 distinct outputs; this version adds positional embeddings).

Selected comparison ARC_N28 vs TF:
- Polynomial: ARC_N28 3/3 median .0003877 vs TF_LR0030 3/3 .0009815 → ARC quality true; params/MAC smaller true.
- Nonpolynomial: ARC_N28 3/3 median .001257 vs TF_LR0010 3/3 .0006290 → ARC quality false (NMSE worse); params/MAC smaller but quality false.
Overall requires both tasks → quality NOT_SUPPORTED and param/MAC NOT_SUPPORTED. All LR candidates learned both tasks 3/3 except TF LR0001 nonpolynomial 2/3; tuned TF is a genuinely learnable baseline here. Verifier PASS 6/6 (9 pre-run hashes+dataset SHA `01b69d9d…`, 73-file archive/1,189,491 bytes, 36 runs, replay max diff1.04e-8 within1e-6, selection/verdict/ledger recomputed). Limits: two synthetic tasks, one 2-layer d16 Transformer, 4-point LR grid, ARC widths14/28, CPU confounded; no modern LLM/Mamba/RWKV/S6/multi-width scaling/language/KV-cache or broad H15/R16/R17/final-target claim.
