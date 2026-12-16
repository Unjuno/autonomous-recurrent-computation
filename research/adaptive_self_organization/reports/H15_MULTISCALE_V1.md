# H15/R16/R17 multi-task multi-width scaling pilot v2 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H15_MULTISCALE_V1.md`; experiment: `../experiments/h15_multiscale_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdicts:** `H15_MULTISCALE_ARC_QUALITY_NOT_SUPPORTED`; `H15_MULTISCALE_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`; verifier PASS 6/6; new attempts 36; ledger 1,541/2000 (remaining 459).

Fresh data seed 2026125000, model seeds 2026125001–5003; two tasks polynomial `[0.5u²,0.5uv,0.5u³]` and nonpolynomial `[0.5sin(πu),0.5|v|,0.5u/(1+v²)]`; horizon6, 6000 updates, batch32, CPU single thread; 6 models ×2 tasks ×3 seeds=36 runs all `ok`. ARC widths14/28/56 (K1 A2 lr0.001; params308/1008/3584, analytic MAC/ex 1,176/4,704/18,816); LSTM hidden8/16/32 (Adam lr0.003; params393/1297/4641, analytic MAC/ex1,947/6,963/26,211).

## Results (median final mean test NMSE unless noted)

| Task | ARC_N14 | ARC_N28 | ARC_N56 | LSTM_H8 | LSTM_H16 | LSTM_H32 |
|---|---:|---:|---:|---:|---:|---:|
| polynomial pass | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| polynomial NMSE | 0.0001455 | 0.0002437 | **0.0001396** | 0.0002840 | **0.0000800** | 0.0001641 |
| nonpolynomial pass | 2/3 | 3/3 | 3/3 | 1/3 | 3/3 | 3/3 |
| nonpolynomial NMSE | 0.003885 | **0.001011** | 0.001390 | 0.006482 | **0.000665** | 0.000975 |

- Largest matched-scale prereg criteria (ARC_N56 vs LSTM_H32):
  - Polynomial: pass 3≥3; ARC NMSE 1.396e-4 ≤ 1.641e-4; ARC params 3,584≤4,641 and MAC 18,816≤26,211 → quality true, param/MAC true.
  - Nonpolynomial: pass 3≥3, params/MAC true, but ARC NMSE 1.390e-3 > 9.749e-4 → quality false, param/MAC false.
  - Overall requires both families: **quality NOT_SUPPORTED**, **param/MAC efficiency NOT_SUPPORTED**.
- Descriptive scaling (R17, 3 points only, no scaling-law claim): polynomial ARC N14/N28/N56 median .000145/.000244/.000140, nonpolynomial .003885/.001011/.001390 (N28 best, N56 worse; non-monotonic). LSTM polynomial .000284/.000080/.000164, nonpolynomial .006482/.000665/.000975 (H16 best). Log-log slopes/ratios recorded in `analysis.json`; width increases 11.6–11.8× params do not monotonically improve NMSE in these fixed-budget runs.
- Verifier PASS 6/6: pre-run 9 hashes + dataset SHA `6cf982c4ded487c64d8a670595c12e6d3e3b377a692bdfb68ead7e09d5335dac`; 73-file archive/843,923 bytes full hash; 36-run grid/records; checkpoint replay ARC/LSTM max abs diff 0 (≤1e-6); summary/scaling/criteria/verdicts/ledger recomputed. No failure occurred.
- Limits: two synthetic tasks, 3 fresh seeds, six fixed-width models, 6000 updates, CPU/NumPy-vs-PyTorch confounded; 3-point descriptive scaling not a scaling-law verification; no tuned Transformer/Mamba/RWKV/S6/GRU, language/KV-cache, circuit-sharing, theorem or final-target claim. Negative here does not rule out tuned architectures or other tasks.
