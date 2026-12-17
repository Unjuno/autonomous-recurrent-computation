# R17 function-count × width acquisition-scaling pilot v1 — result report

Date: 2026-12-17 (Asia/Tokyo). Prereg: `../preregistration/R17_FUNCTION_COUNT_SCALING_V1.md`; experiment: `../experiments/r17_function_count_scaling_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `R17_FUNCTION_COUNT_ACQUISITION_SUPPORTED` (narrow acquisition-time proxy); all9 width×K configs pass3/3 and median first-gate updates nondecreasing K1→2→3 at every width; independent verifier PASS 6/6 with full trajectory replay; new attempts27; cumulative ledger2,189.

Fresh data seed2026127700, model seeds2026127701–7703. Base targets `[0.5u²,0.5uv,0.5u³]`; for K1/2/3 first K targets at active times[1],[1,3],[1,3,5]. Raw train2048/val512/test2048; width14/28/56 K1 A2 horizon6,6000 updates,batch32,lr.001,CPU single thread, validation eval every250,gate all K outputsNMSE≤.01. All27 runs ok; all9 configs gated3/3 without censoring.

## Results (medians over3 seeds)

| Width (params/MAC) | K | Test pass | First-gate median update | Median final test mean NMSE | CPU s |
|---|---:|---:|---:|---:|---:|
| 14 (308/1,176) | 1 | 3/3 | 750 | 0.00001459 | 3.39 |
| 14 | 2 | 3/3 | 1000 | 0.00010573 | 3.38 |
| 14 | 3 | 3/3 | 1250 | 0.00021913 | 3.36 |
| 28 (1,008/4,704) | 1 | 3/3 | 750 | 0.00008828 | 4.22 |
| 28 | 2 | 3/3 | 750 | 0.00004751 | 4.30 |
| 28 | 3 | 3/3 | 1000 | 0.00014895 | 4.22 |
| 56 (3,584/18,816) | 1 | 3/3 | 750 | 0.00002236 | 5.86 |
| 56 | 2 | 3/3 | 1000 | 0.00057914 | 5.97 |
| 56 | 3 | 3/3 | 1250 | 0.00102522 | 5.92 |

- Criteria: `quality_all_configs` true (all9 final test pass3/3); `function_count_monotone` true (W14 750≤1000≤1250; W28 750≤750≤1000; W56 750≤1000≤1250; censored value6001 not used) → `R17_FUNCTION_COUNT_ACQUISITION_SUPPORTED` narrow.
- **Width/quality caveats:** first-gate update is nearly flat with width (slopes log time vs log params K1≈0,K2 .0026,K3 .0020), dominated by250-update checkpoint/median granularity and tiny grid; no parameter-scaling law or width benefit. Final test NMSE nonmonotonic with width/K (e.g., W14 K2 .0001057 vs W28 K2 .0000475 vs W56 K2 .0005791; W56 K3 .0010252). Gate pass3/3 at6000 despite early-gate timing. No final-quality superiority claim.
- Slopes log first-gate vs log K: W14 .4596,W28 .2337,W56 .4596; positive function-count acquisition cost. Targets are nested/different identities (K3 adds u³ absent in K1/2), confounding count vs target difficulty; seed variance and coarse resolution limit interpretation.
- Params308/1008/3584; analytic MAC/ex1176/4704/18816; CPU3.4–5.9s width scaling, NumPy single-thread ARC.

## Verification and artifacts

- Independent verifier `src/h17f_verify.py`: **PASS 6/6** (`experiments/r17_function_count_scaling_v1/verification.json`):8 pre-run text hashes+dataset SHA256 `c317ab99940c9c4aedfd68947f282166c27e06b337874aeaa4e95d80963bc627`; archive55 files/643,299 bytes full hashes(data1,records27,checkpoints27);27-run grid all ok; verifier independently replays all27 full6000-update trajectories with masked RNG, matches every history val_nmse/pass, first_gate_update, final checkpoint max diff0 and val/test NMSE/pass max diff0; params/MAC, summary, criteria, slopes, verdict and ledger(27 new,prior2162,cumulative2189) recomputed.
- Code: `src/h17f_freeze.py`, `src/h17f_runner.py`, `src/h17f_archive_manifest.py`, `src/h17f_verify.py`, reused frozen`model_kernel_v1.py`; config `configs/r17_function_count_scaling_v1.json`; prereg `preregistration/R17_FUNCTION_COUNT_SCALING_V1.md`; experiment `experiments/r17_function_count_scaling_v1/`; external archive `~/ARC_Library/ARC_AOS_r17_function_count_scaling_v1`.
- Limits: one hierarchical synthetic polynomial task, one K1 A2 kernel widths14/28/56, K1/2/3 outputs,3 fresh seeds,6000 updates,250-update gate resolution (no censoring observed), CPU only; nested targets confound count/identity; descriptive slopes cannot establish scaling laws or sharing-rate/movement-cost theory; broad R17/H15/final targets remain NOT_VERIFIED.
