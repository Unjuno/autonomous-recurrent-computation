# H15/R16/R17 multi-task multi-width scaling pilot v2

Status: **COMPLETE — `H15_MULTISCALE_ARC_QUALITY_NOT_SUPPORTED`, `H15_MULTISCALE_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`; verifier PASS 6/6.** New learning attempts **36**; ledger **1,541/2000** (remaining 459).

Fresh data seed 2026125000, model seeds 2026125001–5003, raw uniform[-1,1]² 2048/512/2048; two tasks: polynomial `[0.5u²,0.5uv,0.5u³]` and nonpolynomial `[0.5sin(πu),0.5|v|,0.5u/(1+v²)]`; horizon6, 6000 updates, batch32, CPU single thread. Six models ×2 tasks ×3 seeds=36 runs all `ok`: ARC widths14/28/56 (K1 A2 lr0.001; params308/1008/3584, MAC1176/4704/18816) and LSTM hidden8/16/32 (lr0.003; params393/1297/4641, analytic MAC1947/6963/26211).

Key largest-scale comparison ARC_N56 vs LSTM_H32:
- Polynomial: both 3/3 pass; ARC median NMSE 0.0001396 vs LSTM 0.0001641; ARC params/MAC 3584/18,816 <= 4641/26,211 → both family criteria true.
- Nonpolynomial: both 3/3 pass; ARC median NMSE 0.001390 vs LSTM 0.0009749 → ARC NMSE criterion false; param/MAC true but quality false.
Overall criteria require both tasks → quality NOT_SUPPORTED, param/MAC efficiency NOT_SUPPORTED. Descriptive width scaling: polynomial ARC N14 .0001455/N28 .0002437/N56 .0001396; nonpoly ARC N14 .003885/N28 .001011/N56 .001390; nonpoly LSTM H8 .006482/H16 .000665/H32 .000975. R17 ratios/slopes in `analysis.json` (3 points, descriptive only; no scaling-law claim). Verifier PASS 6/6 (9 pre-run hashes+dataset SHA `6cf982c4…`, 73-file archive/843,923 bytes, 36 runs, checkpoint replay max diff 0, analysis/scaling/verdict/ledger recomputed). Limits: two synthetic tasks, 3 seeds, fixed widths, no tuning, CPU timing confounded; no Transformer/Mamba/RWKV/S6/GRU/language/circuit-sharing or broad H15/R16/R17/final-target claim.
