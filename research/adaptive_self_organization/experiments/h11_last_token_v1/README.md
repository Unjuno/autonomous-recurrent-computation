# H11/R14/R15 last-token recall prototype v1

Status: **COMPLETE — `H11_LAST_TOKEN_LENGTH_GENERALIZATION_SUPPORTED`; verifier PASS 6/6.** New learning attempts **3**; ledger **1,367/2000** (remaining 633).

- [analysis.json](analysis.json), [runs.csv](runs.csv), [h11_last_manifest.json](h11_last_manifest.json), [archive_manifest.csv](archive_manifest.csv) (7 files / 101,947 bytes), [verification.json](verification.json)
- Prereg: [`../../preregistration/H11_LAST_TOKEN_LONG_V1.md`](../../preregistration/H11_LAST_TOKEN_LONG_V1.md)
- Report: [`../../reports/H11_LAST_TOKEN_V1.md`](../../reports/H11_LAST_TOKEN_V1.md)

Fresh data seed 2026123400, model seeds 2026123401–3403, width14, 5000 updates, batch64, lr0.003, clip1.0; safe fixed-state token-I/O model (`h_{t+1}=phi(W h_t+E[x_t])`, fixed readout, 224 params) trained on length-8 last-token bit recall, tested 8/16/32/64/128. All 3 seeds: val acc 1.000, test acc 1.000 at all lengths, test MSE ~4e-7; verdict `H11_LAST_TOKEN_LENGTH_GENERALIZATION_SUPPORTED`. Verifier PASS 6/6 (pre-run hashes+dataset SHA `a25b03e7…`, 7-file archive hash, 3 records, all-length checkpoint replay max diff 0.0, verdict/ledger). Limit: trivial last-token recall only, not parity (parity failed), not language/vocab/KV-cache capability; analysis limit string inherited "Binary parity" wording from template but task is last-token recall.
