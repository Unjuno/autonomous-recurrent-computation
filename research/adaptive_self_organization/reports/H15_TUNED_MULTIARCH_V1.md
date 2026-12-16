# H15/R16/R17 tuned multi-architecture multi-task pilot v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H15_TUNED_MULTIARCH_V1.md`; experiment: `../experiments/h15_tuned_multiarch_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdicts:** `H15_TUNED_MULTIARCH_ARC_QUALITY_SUPPORTED`; `H15_TUNED_MULTIARCH_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`; per-family: LSTM quality+param/MAC supported, GRU quality supported/param-MAC not supported; verifier PASS 6/6; new attempts 48; ledger 1,625/2000 (remaining 375).

Fresh data seed 2026125400, model seeds 2026125401–5403; tasks polynomial `[0.5u²,0.5uv,0.5u³]` and nonpolynomial `[0.5sin(πu),0.5|v|,0.5u/(1+v²)]`; raw train2048/val512/test2048; horizon6, 6000 updates, batch32, CPU single thread. 8 models ×2 tasks ×3 seeds=48 runs all `ok`: ARC_N14/N28 (K1 A2 lr0.001; params308/1008, MAC1176/4704), LSTM_H16 LR {0.0003,0.001,0.003} (params1297, MAC6963), GRU_H16 LR {0.0003,0.001,0.003} (params977, MAC5235). Validation-only selection picked LR0030 for LSTM and GRU on both tasks.

## Selected comparison (medians across 3 seeds)

| Task | Model | Val pass | Test pass | Median test NMSE | Params | MAC/ex |
|---|---|---:|---:|---:|---:|---:|
| polynomial | ARC_N28 | 3/3 | 3/3 | **0.0001048** | 1008 | 4704 |
| polynomial | LSTM_H16_LR0030 (selected) | 3/3 | 3/3 | 0.0001339 | 1297 | 6963 |
| polynomial | GRU_H16_LR0030 (selected) | 3/3 | 3/3 | 0.0002462 | 977 | 5235 |
| nonpolynomial | ARC_N28 | 3/3 | 3/3 | **0.001022** | 1008 | 4704 |
| nonpolynomial | LSTM_H16_LR0030 (selected) | 3/3 | 3/3 | 0.002330 | 1297 | 6963 |
| nonpolynomial | GRU_H16_LR0030 (selected) | 3/3 | 3/3 | 0.001818 | 977 | 5235 |

- All LR candidate summaries recorded in `analysis.json`; lower LRs often failed nonpolynomial gate (LSTM LR0003/LR0010 0/3, GRU LR0003 0/3, LR0010 2/3). Selected LR0030 passed all seeds on both tasks for both baselines.
- Prereg criteria ARC_N28 vs selected baseline per task:
  - LSTM: quality true on both tasks; ARC params1008<=1297 and MAC4704<=6963 → param/MAC efficiency true on both tasks → `H15_TUNED_LSTM_ARC_QUALITY_SUPPORTED`, `H15_TUNED_LSTM_ARC_PARAM_MAC_EFFICIENCY_SUPPORTED`.
  - GRU: quality true on both tasks; ARC MAC4704<=5235 but params1008>977 → `H15_TUNED_GRU_ARC_QUALITY_SUPPORTED`, `H15_TUNED_GRU_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`.
  - Overall `H15_TUNED_MULTIARCH_ARC_QUALITY_SUPPORTED`; overall param/MAC efficiency NOT_SUPPORTED due GRU parameter count.
- Verifier PASS 6/6: pre-run 10 hashes + dataset SHA `8112dcae473214ecdcc1522fc01cf7a874ffcb202c9a6b8c9f35c20bd5180d79`; 97-file archive/792,951 bytes full hash; 48-run grid/records; checkpoint replay ARC/LSTM/GRU max abs diff 0 (≤1e-6); summary/selected/criteria/verdicts/ledger recomputed. No failure occurred.
- Limits: two synthetic tasks, 3 fresh seeds, one hidden size16 per recurrent baseline, 3-point LR grid selected on validation, ARC widths14/28 fixed lr, 6000 updates, CPU/NumPy-vs-PyTorch timing confounded. No Transformer/Mamba/RWKV/S6/multi-width recurrent LR sweep, language/KV-cache, scaling-law or broad H15/R16/R17/final-target claim; results apply only to this bounded tuned comparison.
