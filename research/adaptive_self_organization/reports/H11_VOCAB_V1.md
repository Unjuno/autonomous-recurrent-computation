# H11/R14/R15 vocabulary-output last-token prototype v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H11_VOCAB_LONG_V1.md`; experiment: `../experiments/h11_vocab_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H11_VOCAB_LENGTH_GENERALIZATION_SUPPORTED`; verifier PASS 6/6; new learning attempts 3; ledger 1,382/2000 (remaining 618).

Fresh data seed 2026123700, model seeds 2026123701–3703; width14, 3000 updates, batch64, lr0.003; fixed-state token-I/O prototype with vocabulary 4 and 4 fixed readouts (252 params); train L=8 last-token class, test L=8/16/32/64/128. All 3 seeds val acc 1.000, test acc 1.000 at every length. Verifier PASS 6/6 (pre-run 8 text hashes+dataset SHA `4d66667c…`, 7-file archive / 167,945 bytes, 3-run grid, all-length checkpoint quality replay max diff 0.0, analysis/verdict/ledger). Limits: toy vocabulary-4 last-token recall only, no language/semantics/KV-cache baseline/capacity bound; no broad H11/R14/R15/final-target claim.
