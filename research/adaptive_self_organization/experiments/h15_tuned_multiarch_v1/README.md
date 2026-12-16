# H15/R16/R17 tuned multi-architecture multi-task pilot v1

Status: **COMPLETE — `H15_TUNED_MULTIARCH_ARC_QUALITY_SUPPORTED`, `H15_TUNED_MULTIARCH_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`; verifier PASS 6/6.** New learning attempts **48**; ledger **1,625/2000** (remaining 375).

Fresh data seed 2026125400, model seeds 2026125401–5403, two tasks polynomial/nonpolynomial, raw uniform[-1,1]² 2048/512/2048; horizon6, 6000 updates, batch32, CPU single thread; 8 configs ×2 tasks ×3 seeds=48 runs all `ok`: ARC_N14/N28 (lr0.001; params308/1008, MAC1176/4704); LSTM_H16 and GRU_H16 each with LR candidates {0.0003,0.001,0.003} (params1297/977; MAC6963/5235). Validation-only selection (val pass count → val median NMSE → config order) picked LR0030 for both architectures on both tasks.

Selected comparison ARC_N28 vs validation-selected LSTM/GRU:
- Polynomial: ARC_N28 3/3 test pass median 0.0001048 vs LSTM_H16_LR0030 3/3 .0001339 vs GRU_H16_LR0030 3/3 .0002462 → ARC quality true vs both.
- Nonpolynomial: ARC_N28 3/3 median 0.001022 vs LSTM_H16_LR0030 3/3 .002330 vs GRU_H16_LR0030 3/3 .001818 → ARC quality true vs both.
- Param/MAC: ARC_N28 params1008/MAC4704 <= LSTM1297/6963 true; vs GRU params1008>977 (MAC4704<=5235) false.
Verdicts: `H15_TUNED_LSTM_ARC_QUALITY_SUPPORTED`, `H15_TUNED_LSTM_ARC_PARAM_MAC_EFFICIENCY_SUPPORTED`; `H15_TUNED_GRU_ARC_QUALITY_SUPPORTED`, `H15_TUNED_GRU_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`; overall `H15_TUNED_MULTIARCH_ARC_QUALITY_SUPPORTED`, overall param/MAC `NOT_SUPPORTED`. Verifier PASS 6/6 (10 pre-run hashes+dataset SHA `8112dcae…`, 97-file archive/792,951 bytes, 48 runs, checkpoint replay max diff 0, selection/criteria/verdict/ledger recomputed). Limits: 2 synthetic tasks, 3 seeds, hidden16 one size per LSTM/GRU, 3-point LR grid only, ARC widths14/28, 6000 updates, CPU timing confounded; no Transformer/Mamba/RWKV/S6/language/KV-cache/scaling-law or broad H15/R16/R17/final-target claim.
