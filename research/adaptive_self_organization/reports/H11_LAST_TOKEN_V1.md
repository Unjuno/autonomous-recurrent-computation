# H11/R14/R15 last-token recall prototype v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: [`../preregistration/H11_LAST_TOKEN_LONG_V1.md`](../preregistration/H11_LAST_TOKEN_LONG_V1.md);
experiment: [`../experiments/h11_last_token_v1/README.md`](../experiments/h11_last_token_v1/README.md);
ledger: [`../HYPOTHESIS_LEDGER.md`](../HYPOTHESIS_LEDGER.md).

## Verdict

**COMPLETE — verifier PASS 6/6; new learning attempts 3; ledger 1,367/2000 (remaining 633).**
Predeclared outcome **`H11_LAST_TOKEN_LENGTH_GENERALIZATION_SUPPORTED`**.

## Results

Fresh data seed 2026123400, model seeds 2026123401–3403, width14, 5000 updates, batch64, Adam lr0.003, clip1.0; fixed-state token-I/O prototype `h_{t+1}=phi(W h_t+E[x_t])`, fixed readout `(h[12]-h[13])/sqrt2`, 224 params; train last-token bit recall L=8, test L=8/16/32/64/128.

| Length | Median test acc | Median test MSE |
|---:|---:|---:|
| 8 | 1.0000 | 2.10e-7 |
| 16 | 1.0000 | 4.85e-7 |
| 32 | 1.0000 | 4.42e-7 |
| 64 | 1.0000 | 4.35e-7 |
| 128 | 1.0000 | 4.63e-7 |

All 3 seeds val acc 1.000; all test accuracies 1.000. Verifier PASS 6/6 (pre-run 8 text hashes+dataset SHA `a25b03e7…`, 7-file archive / 101,947 bytes full hash, 3-run grid, all-length checkpoint replay max diff 0.0, verdict/ledger). The prior parity prototype failed (`H11_PARITY_NOT_LEARNED`, ledgers unchanged) — this stronger last-token task is learned and length-generalizes to 128 on this small fixed-state prototype.

## Limits

Trivial binary last-token recall only; tiny width14 single model, fixed readout, 1 data seed/3 model seeds; no language, vocabulary output, KV-cache comparison, capacity/information bound or broad H11/R14/R15 claim. The analysis.json `limits` string inherited "Binary parity only" wording from template; actual task is last-token recall. Any follow-up needs a new preregistered version within remaining 633/2000 attempts.
