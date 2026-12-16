# H11/R14/R15 first-token retention prototype v1

Status: **COMPLETE — learned at L8, `H11_FIRST_TOKEN_LENGTH_GENERALIZATION_NOT_SUPPORTED`; verifier v2 PASS 6/6.** New learning attempts **3**; ledger **1,385/2000** (remaining 615).

Fresh data seed 2026123800, model seeds 2026123801–3803, width14, vocab4 fixed-state token-I/O with random distractors, 3000 updates, batch64, lr0.003; train L8 first-token class, test L8/16/32/64/128. Val acc 1.000 all seeds; test acc medians L8 1.000, L16 0.947, L32 0.678, L64 0.672, L128 0.668 → length generalization NOT_SUPPORTED (32/64/128 below 0.80/0.70/0.65 thresholds). Verifier v2 PASS 6/6; v1 ledger-expectation fails preserved (`verification_v1_fail.json`, `attempt1_verify_error.txt`). Archive 7 files / 167,920 bytes; dataset SHA `2af92707…`. Toy vocab-4 first-token retention only; no language/KV capability claim. Prereg: `../../preregistration/H11_FIRST_TOKEN_V1.md`; Report: `../../reports/H11_FIRST_TOKEN_V1.md`.
