# H15/R16 ARC vs standard LSTM baseline pilot v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H15_LSTM_BASELINE_V1.md`; experiment: `../experiments/h15_lstm_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H15_LSTM_ARC_QUALITY_SUPPORTED`; `H15_LSTM_ARC_PARAM_EFFICIENCY_SUPPORTED`; verifier PASS 6/6; new attempts 9; ledger 1,433/2000 (remaining 567).

Fresh data seed 2026124300, model seeds 2026124301–4303; task [0.5u²,0.5uv,0.5u³], horizon 6, 6000 updates, batch 32, CPU single thread. 3 models × 3 seeds = 9 runs, all `ok`.

| Model | Test pass | Median final test mean NMSE | Params | Analytic MAC/ex | Median CPU s |
|---|---:|---:|---:|---:|---:|
| ARC_N14 | 3/3 | 0.0001188 | 308 | 1,176 | 3.313 |
| ARC_N28 | 3/3 | 0.0000815 | 1,008 | 4,704 | 4.187 |
| LSTM_H8 | 3/3 | 0.0002857 | 393 | 1,947 | 7.969 |

Matched ARC_N14 vs LSTM_H8 criteria: test pass counts tied at 3/3 and ARC_N14 median NMSE lower (0.0001188 vs 0.0002857), so quality supported; ARC_N14 params 308 <= 393 and analytic MAC 1,176 <= 1,947, so param/MAC efficiency supported under preregistered criteria. Descriptive R17 cross-width ratio ARC_N28/ARC_N14 median test mean = 0.686 (descriptive only; widths differ in params and MACs). Verifier PASS 6/6 (pre-run 9 hashes + dataset SHA `52940999…`, 19-file archive / 254,376 bytes, 9 runs, LSTM checkpoint replay max abs diff 0 within 1e-8, verdict/ledger recomputed). Limits: one task, 3 fresh seeds, one small untuned LSTM baseline with learned scalar readout and repeated input; CPU timing NumPy-vs-PyTorch confounded; no Transformer/Mamba/RWKV/language/GPU/FLOP matching or broad H15/R16/R17/final-target claim.
