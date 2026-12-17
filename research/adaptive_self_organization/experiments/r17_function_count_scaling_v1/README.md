# R17 function-count × width acquisition-scaling pilot v1

Status: **COMPLETE — `R17_FUNCTION_COUNT_ACQUISITION_SUPPORTED` (narrow acquisition-time proxy); all9 width×K configs pass3/3, median first-gate updates nondecreasing K=1→2→3 at each width; independent verifier PASS 6/6 (full trajectory replay).** New learning attempts **27** (3 widths×3 counts×3 seeds); cumulative ledger **2,189** under user-authorized no-fixed-cap phase.

Fresh data seed2026127700, model seeds2026127701–7703. Base targets `[0.5u²,0.5uv,0.5u³]`, raw uniform[-1,1]^2 train2048/validation512/test2048. For K=1/2/3 acquire first K targets at active output times `[1]`, `[1,3]`, `[1,3,5]`. Kernel K1 A2 horizon6,widths14/28/56, batch32,Adam lr0.001,clip1.0,CPU single thread,6000 updates,validation eval every250,gate all K active NMSE≤0.01. 27 runs all `ok`, censored count0 all configs.

## Results (medians over3 seeds)

| Width (params/MAC) | K | Test pass | First-gate median update | Gated/censored | Median final test mean NMSE | CPU s |
|---|---:|---:|---:|---:|---:|---:|
| 14 (308/1,176) | 1 | 3/3 | 750 | 3/0 | 0.00001459 | 3.39 |
| 14 | 2 | 3/3 | 1000 | 3/0 | 0.00010573 | 3.38 |
| 14 | 3 | 3/3 | 1250 | 3/0 | 0.00021913 | 3.36 |
| 28 (1,008/4,704) | 1 | 3/3 | 750 | 3/0 | 0.00008828 | 4.22 |
| 28 | 2 | 3/3 | 750 | 3/0 | 0.00004751 | 4.30 |
| 28 | 3 | 3/3 | 1000 | 3/0 | 0.00014895 | 4.22 |
| 56 (3,584/18,816) | 1 | 3/3 | 750 | 3/0 | 0.00002236 | 5.86 |
| 56 | 2 | 3/3 | 1000 | 3/0 | 0.00057914 | 5.97 |
| 56 | 3 | 3/3 | 1250 | 3/0 | 0.00102522 | 5.92 |

- Frozen criteria: `quality_all_configs` all9 final test pass count3/3 **true**; `function_count_monotone` median first-gate value nondecreasing K=1≤K=2≤K=3 for each width **true** (width14 750/1000/1250; width28 750/750/1000; width56 750/1000/1250; censored value6001 not needed). Verdict **`R17_FUNCTION_COUNT_ACQUISITION_SUPPORTED`** narrow.
- Width effect nuance: median first-gate update is essentially flat across widths (all start at750 for K1; K2 1000 at W14/W56 but750 atW28; K3 1250 atW14/W56/1000 atW28). Descriptive slopes log first-gate vs log params are ~0 (K1 −1.4e-15,K2 .00264,K3 .00205) — likely dominated by250-update checkpoint/median resolution and small grid; these data do **not** establish parameter-scaling laws or a width benefit. Slopes log first-gate vs log(K): W14 .4596,W28 .2337,W56 .4596 (positive function-count cost).
- Final test NMSE is **not monotonic** with width or K and shows seed/task variance: e.g., W14 K2 .0001057 vs W28 K2 .0000475 vs W56 K2 .0005791; W56 K3 .0010252. Passing gate3/3 occurs at6000 updates even when early gate delayed. No claim that wider networks yield better final quality or fewer updates.
- Params308/1,008/3,584; analytic MAC/ex1,176/4,704/18,816; CPU grows3.4→5.9s with width, single-thread NumPy ARC only.
- Nested targets K differ in output count and function identity (K3 includes u³ term absent inK1/2), so function-count cost is confounded with target-set difficulty; residual seed variance and coarse gate resolution limit interpretation.

## Verification and limits

Independent verifier `h17f_verify.py`: **PASS 6/6**. Pre-run manifest8 text files+dataset SHA256 `c317ab99940c9c4aedfd68947f282166c27e06b337874aeaa4e95d80963bc627`; archive55 files /643,299 bytes full-hash checked (data1, records27, checkpoints27);27-run grid all `ok`; verifier independently replays all27 full6000-update training trajectories from orthogonal seeds/masked minibatch RNG, matches every history val_nmse/pass, first_gate_update, final checkpoint weights max diff0 and final val/test NMSE/pass max diff0; params/MAC, summary, criteria, slopes, verdict and ledger(27 new, prior2162, cumulative2189) recomputed. Limits: one hierarchical synthetic polynomial task, one K1 A2 kernel widths14/28/56, K1/2/3 outputs,3 fresh seeds,6000 updates,250-update gate resolution censoring none observed, CPU only; nested targets confound count/identity; descriptive3-point/250-step slopes cannot establish scaling laws or sharing-rate/movement-cost theory; broad R17/H15/final targets remain NOT_VERIFIED.
