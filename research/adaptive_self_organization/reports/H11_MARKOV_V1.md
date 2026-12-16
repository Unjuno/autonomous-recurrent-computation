# H11/R14/R15 order-2 Markov next-token prediction prototype v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H11_MARKOV_V1.md`; experiment: `../experiments/h11_markov_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H11_MARKOV_LENGTH_GENERALIZATION_SUPPORTED`; verifier PASS 6/6; new attempts 6; ledger 1,505/2000 (remaining 495).

Fresh data seed 2026124900, model seeds 2026124901–4903; deterministic 4-token order-2 Markov language `token_i=T[token_{i-2},token_{i-1}]` with `T=[[2,0,3,1],[3,2,0,1],[1,3,2,0],[0,1,3,2]]`; next-token prediction after each token at positions t=1..L-2; train length8, test lengths 8/16/32/64/128; fixed-state dense W + token embedding E + fixed 4-class readout pairs, no KV cache/attention/learned output head; 5000 updates, batch64, Adam lr0.003, CPU single thread; 2 widths ×3 seeds=6 runs all `ok`.

| Width | Params | Val pass | Median val acc | L8 | L16 | L32 | L64 | L128 | CPU s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 14 | 252 | 3/3 | 0.9710 | 0.9663 | 0.9868 | 0.9941 | 0.9969 | 0.9984 | 26.78 |
| 28 | 896 | 3/3 | 0.9880 | 0.9891 | 0.9959 | 0.9978 | 0.9990 | 0.9995 | 27.50 |

- Prereg thresholds L16≥0.90, L32≥0.85, L64≥0.80, L128≥0.75: both widths learned (all seeds val≥0.90) and met all thresholds → width verdicts SUPPORTED/SUPPORTED, overall `H11_MARKOV_LENGTH_GENERALIZATION_SUPPORTED`.
- This shows the tiny fixed-state token-I/O model can learn this deterministic finite-state next-token rule and maintain it to length128 without a KV cache. Test accuracy slightly increases with length because longer sequences contain more post-warmup rule-following positions while the first transition pairs are identical distribution; not a length-scaling law.
- Verifier PASS 6/6: pre-run 8 hashes + dataset SHA `d0592d45d6da2d6e93ac3ad0732c0387b11d180798feb082be1013867d952b51`; 13-file archive/66,280 bytes full hash; 6-run grid/records; checkpoint replay of val/test accuracies and MSEs at all lengths max abs diff 0 (≤1e-6); analysis/verdict/ledger recomputed. No failure occurred.
- Limits: deterministic toy 4-token order-2 finite-state table, two widths, 3 fresh seeds, fixed readout pairs, CPU only; no natural language, semantics, reasoning, empirical Transformer/KV-cache baseline, capacity bound, GPU/FLOP matching, or broad H11/R14/R15/final-target claim. Fixed state size is structural (no KV cache) and is not a measured resource-efficiency result; H13 memory accounting remains arithmetic-only.
