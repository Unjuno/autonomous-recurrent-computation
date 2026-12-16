# H11/R14/R15 token-I/O parity prototype v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg:
[`../preregistration/H11_TOKEN_IO_PARITY_V1.md`](../preregistration/H11_TOKEN_IO_PARITY_V1.md);
experiment: [`../experiments/h11_token_io_parity_v1/README.md`](../experiments/h11_token_io_parity_v1/README.md);
ledger: [`../HYPOTHESIS_LEDGER.md`](../HYPOTHESIS_LEDGER.md).

## Verdict

**COMPLETE — verifier v2 PASS 6/6; new learning attempts 3; ledger 1,355/2000 (remaining 645).**
Predeclared outcome **`H11_PARITY_NOT_LEARNED`**. The minimal fixed-state token-I/O prototype did not learn length-8 binary parity (final validation accuracy 0.521–0.551, below the 0.90 criterion); test accuracy at all lengths 8/16/32/64/128 is at chance (~0.49–0.51).

## Results

Fresh data seed 2026123200, model seeds 2026123201–3203, width 14, 5000 updates, batch64, Adam lr0.003, clip1.0. Prototype `h_{t+1}=phi(W h_t + E[x_t])`, dense W 14×14, binary token embedding E 2×14, fixed readout `(h[12]-h[13])/sqrt2`, 224 params; train parity length 8.

| Length | Median test accuracy | Median test MSE |
|---:|---:|---:|
| 8 | 0.5068 | 0.6591 |
| 16 | 0.4883 | 1.2039 |
| 32 | 0.5146 | 1.1173 |
| 64 | 0.4961 | 1.2157 |
| 128 | 0.4854 | 1.1842 |

- Final val acc length 8 per seed: 0.5508, 0.5215, 0.5410. Learned condition (all >=0.90) false → `H11_PARITY_NOT_LEARNED`; length-generalization criterion not evaluated.
- Verifier `src/h11_verify_v2.py` PASS 6/6: pre-run manifest 8 text hashes+dataset SHA `f724ec79…`; 7-file archive full hash (dataset, 3 records, 3 checkpoints); 3-run grid; all-length checkpoint replay max diff 0.0; analysis/verdict/ledger recomputation.
- Attempt1 aborted before any record/checkpoint due to `torch.where` evaluating unsafe branch denominators (`attempt1_error.txt`); frozen v1 scripts unchanged; v2 model clamps branch inputs safely (identical on selected branch); v2 runner/verify used.

## Limits

Binary parity only; one tiny width-14 fixed-state prototype with fixed readout, one data seed/3 model seeds, 5000 updates, CPU. No language, vocabulary output, KV-cache baseline, memory-capacity bound, information-theoretic limit or broad H11/R14/R15 claim. Negative result for this minimal prototype/hyperparameter setting; any follow-up requires a new preregistered version within remaining 645/2000 attempts.
