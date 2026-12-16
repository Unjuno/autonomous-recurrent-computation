# H11/R14/R15 token-I/O parity prototype v1

Status: **COMPLETE — verdict `H11_PARITY_NOT_LEARNED`; verifier v2 PASS 6/6.** New learning attempts **3**; ledger **1,355/2000** (remaining 645).

- [analysis.json](analysis.json), [runs.csv](runs.csv), [h11_manifest.json](h11_manifest.json), [archive_manifest.csv](archive_manifest.csv) (7 files / 102,206 bytes), [verification.json](verification.json), [attempt1_error.txt](attempt1_error.txt)
- Prereg: [`../../preregistration/H11_TOKEN_IO_PARITY_V1.md`](../../preregistration/H11_TOKEN_IO_PARITY_V1.md)
- Report: [`../../reports/H11_TOKEN_IO_PARITY_V1.md`](../../reports/H11_TOKEN_IO_PARITY_V1.md)

Fresh data seed 2026123200, model seeds 2026123201–3203, width 14, updates 5000, batch64, Adam lr0.003, clip1.0; fixed-state token-I/O prototype: `h_{t+1}=phi(W h_t + E[x_t])` with dense W 14×14, binary token embedding E 2×14, fixed readout `(h[12]-h[13])/sqrt2`, 224 params; train parity length 8, test lengths 8/16/32/64/128. Pre-run manifest 8 text files+dataset SHA256 `f724ec79…`. Attempt1 failed on torch.where branch-denominator NaN before any record (`attempt1_error.txt`); v1 scripts unchanged; v2 model clamps branch inputs safely and v2 runner/verify used.

## Results (3 seeds)

| Length | Median test accuracy | Median test MSE |
|---:|---:|---:|
| 8 | 0.5068 | 0.6591 |
| 16 | 0.4883 | 1.2039 |
| 32 | 0.5146 | 1.1173 |
| 64 | 0.4961 | 1.2157 |
| 128 | 0.4854 | 1.1842 |

Final validation accuracy length 8: 0.5508, 0.5215, 0.5410 (all below 0.90). `H11_PARITY_LEARNED` criterion failed → **`H11_PARITY_NOT_LEARNED`**; length-generalization rule not evaluated. Verifier v2 PASS 6/6 (8 pre-run text hashes+dataset SHA, 7-file archive full hash, 3 runs, all-length checkpoint replay max diff 0.0, analysis/verdict/ledger). Limits: binary parity only, tiny width 14 fixed-state token-I/O prototype, one data seed/3 model seeds, no language/vocab/KV-cache baseline/capacity bound; negative prototype result only.
