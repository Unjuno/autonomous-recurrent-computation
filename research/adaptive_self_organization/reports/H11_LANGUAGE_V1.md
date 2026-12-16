# H11/R14/R15 tiny language/token-I/O prototype v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H11_LANGUAGE_PROTOTYPE_V1.md`; experiment: `../experiments/h11_language_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H11_LANGUAGE_PROTOTYPE_NOT_SUPPORTED`; task verdicts `H11_LANG_ASSOC_RECALL_NOT_LEARNED`, `H11_LANG_DYCK1_NOT_SUPPORTED`; verifier PASS 6/6; new attempts 12; ledger 1,445/2000 (remaining 555).

Fresh data seed 2026124400, model seeds 2026124401–4403; two tasks × widths 14 and 28 = 12 runs, all `ok`; 4000 updates, batch 64, Adam lr 0.003, CPU single thread. Model: dense fixed-state W, learned token embedding E, fixed bounded phi, n_classes fixed readout pairs `(h[2c]-h[2c+1])/sqrt(2)`; no learned output head/KV cache.

| Task | Width | Val pass | Median val acc | Test medians | Params | CPU s |
|---|---:|---:|---:|---|---:|---:|
| ASSOC_RECALL | 14 | 0/3 | 0.5215 | L7 .526, L15 .360, L31 .274, L63 .284, L127 .236 | 1,148 | 13.00 |
| ASSOC_RECALL | 28 | 0/3 | 0.4883 | L7 .508, L15 .345, L31 .295, L63 .273, L127 .237 | 2,688 | 13.30 |
| DYCK1 | 14 | 3/3 | 1.0000 | L8 1.000, L16 .536, L32 .577, L64 .489, L128 .523 | 224 | 14.17 |
| DYCK1 | 28 | 3/3 | 1.0000 | L8 1.000, L16–L128 all .500 | 840 | 14.38 |

- ASSOC_RECALL failed validation gate (0.90) at both widths, so task verdict `H11_LANG_ASSOC_RECALL_NOT_LEARNED` (chance 0.25; below-chance not claimed, test accuracies above chance only at small lengths).
- DYCK1 learned train length 8 (both widths, all seeds val 1.0) but no width met preregistered length thresholds (L32>=0.80, L64>=0.70, L128>=0.65), so `H11_LANG_DYCK1_NOT_SUPPORTED`. Width14 retains modest above-chance accuracy at some longer lengths but not threshold; width28 collapsed to chance 0.50 beyond training length.
- Verifier PASS 6/6: pre-run 8 hashes + dataset SHA `5c19b7d6…`, 25-file archive / 479,235 bytes full hash, 12-run grid/records, checkpoint replay max abs diff 0 (within 1e-6), verdict/ledger recomputed. No failed training attempt or verifier rerun occurred for this study.
- Limits: tiny synthetic tasks only, fixed readout pairs on few hidden coordinates, widths 14/28, 3 seeds, one data seed, CPU only; no natural language, semantics, world knowledge, Transformer/KV-cache baseline, capacity bound, GPU/FLOP matching, or broad H11/R14/R15/final-target claim. These are negative/limited prototypes, not proof that all ARC language models fail.
