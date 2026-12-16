# H11/R14/R15 first-token retention prototype v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H11_FIRST_TOKEN_V1.md`; experiment: `../experiments/h11_first_token_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** learned at L=8 but **`H11_FIRST_TOKEN_LENGTH_GENERALIZATION_NOT_SUPPORTED`**; verifier v2 PASS 6/6; new learning attempts 3; ledger 1,385/2000 (remaining 615).

Fresh data seed 2026123800, model seeds 2026123801–3803, width14 vocab4 token-I/O with random distractors; 3000 updates, batch64, lr0.003; train L8 first-token class, test L8/16/32/64/128. All 3 seeds val acc 1.000; test acc medians: L8 1.000, L16 0.947, L32 0.678, L64 0.672, L128 0.668. Learned condition true; length thresholds (L32>=0.80, L64>=0.70, L128>=0.65) failed → NOT_SUPPORTED. Verifier v2 PASS 6/6 (8 pre-run hashes+dataset SHA `2af92707…`, 7-file archive / 167,920 bytes, 3 runs, all-length checkpoint replay max diff 0.0, verdict/ledger); v1 verifier failed only on copied prior-ledger expectation, preserved as `verification_v1_fail.json` / `attempt1_verify_error.txt`. Limits: toy vocab-4 first-token retention with random distractors only; no language/semantics/KV/capacity/final-target claim. Remaining 615/2000.
