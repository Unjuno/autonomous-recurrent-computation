# R17/H15 multi-architecture function-count acquisition-scaling pilot v1 — result report

Date: 2026-12-17 (Asia/Tokyo). Prereg: `../preregistration/R17_MULTIARCH_FUNCTION_SCALING_V1.md`; experiment: `../experiments/r17_multiarch_function_scaling_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `R17_ARCH_FUNCTION_COUNT_ACQUISITION_NOT_SUPPORTED`; all9 architecture×K configs final test pass3/3 but function-count monotonicity fails for Transformer; independent verifier v3 PASS6/6 with full trajectory replay; new attempts27; cumulative ledger2,216.

Fresh data seed2026127800, model seeds2026127801–7803. Base targets `[0.5u²,0.5uv,0.5u³]`; K1/2/3 first K at active times[1],[1,3],[1,3,5]; train2048/val512/test2048; horizon6,batch32,6000 updates,clip1,validation every250,gate all output NMSE≤.01,CPU single thread. Models fixed lr: ARC_N28 lr.001; GRU_H16 lr.003; TF2L_D16 lr.003.27 runs all ok; no censoring.

## Results (medians over3 seeds)

| Architecture (params/MAC) | K | Test pass | First-gate median | Median final test mean NMSE | CPU s |
|---|---:|---:|---:|---:|---:|
| ARC_N28 (1008/4704) | 1 | 3/3 | 500 | 0.00000650 | 4.09 |
| ARC_N28 | 2 | 3/3 | 750 | 0.00010313 | 4.03 |
| ARC_N28 | 3 | 3/3 | 750 | 0.00011051 | 4.00 |
| GRU_H16 (977/5235) | 1 | 3/3 | 250 | 0.00004517 | 11.17 |
| GRU_H16 | 2 | 3/3 | 500 | 0.00023051 | 11.23 |
| GRU_H16 | 3 | 3/3 | 500 | 0.00069676 | 11.23 |
| TF2L_D16 (4609/24816) | 1 | 3/3 | 1000 | 0.00125403 | 22.72 |
| TF2L_D16 | 2 | 3/3 | 750 | 0.00038691 | 23.00 |
| TF2L_D16 | 3 | 3/3 | 750 | 0.00077517 | 22.48 |

- Criteria: `quality_all_configs` true; `function_count_monotone` false because TF K1 1000 >K2/K3 750 (ARC 500≤750≤750 true; GRU250≤500≤500 true) → `R17_ARCH_FUNCTION_COUNT_ACQUISITION_NOT_SUPPORTED`.
- Transformer anomaly: K1 slower/worse (.001254,1000) than K2 (.000387,750) and K3 (.000775,750); nested target identity, fixed lr, optimization variance and250-update coarse gate confound simple output-count cost. ARC/GRU monotone nondecreasing medians.
- K=3 cross-architecture: GRU fastest first-gate500 vs ARC/TF750; ARC best final NMSE .0001105 vs GRU .0006968/TF .0007752; params ARC1008,GRU977,TF4609; MAC4704,5235,24816; CPU4.0/11.2/22.5s confounded. No broad superiority/scaling-law claim.
- Slopes log first-gate vs logK: ARC .3923,GRU .6707,TF −.2784. All runs final pass3/3 at6000.
- **Preserved failures:** v1 runner completed9 ARC runs then crashed on first GRU eval due reindexing already K-sliced torch outputs (`attempt1_runner_error.txt`); v1 unchanged, runner_v2 fixed `nmse_cols` and reused9 records, completing18 torch runs. Verifier v2 crashed list-vs-float comparison (`attempt2_verify_error.txt`); v3 fixed via `np.asarray` and passed6/6 full replay.

## Verification and artifacts

- Independent verifier `src/h17m_verify_v3.py`: **PASS 6/6** (`experiments/r17_multiarch_function_scaling_v1/verification.json`):10 pre-run text hashes+dataset SHA256 `60559abd743f6f0b0e462a0f9215707cf78d51127dc4ffd4d8704701ac4774a9`; archive55 files/701,867 bytes full hashes(data1,records27,checkpoints27);27-run grid all ok; verifier replays all27 full6000-update trajectories, matches histories/val-pass/first_gate, final checkpoints max diff0, final metrics max diff0; params/MAC, summary, criteria, slopes, K3 cross-architecture stats, verdict, ledger(27 new,prior2189,cumulative2216) recomputed.
- Code: `src/h17m_freeze.py`, `src/h17m_runner.py`, `src/h17m_runner_v2.py`, `src/h17m_archive_manifest.py`, `src/h17m_verify.py`, `src/h17m_verify_v2.py`, `src/h17m_verify_v3.py`, reused frozen`model_kernel_v1.py`/`h15_gru_model.py`/`h15_tf2_model.py`; config `configs/r17_multiarch_function_scaling_v1.json`; prereg `preregistration/R17_MULTIARCH_FUNCTION_SCALING_V1.md`; experiment `experiments/r17_multiarch_function_scaling_v1/`; external archive `~/ARC_Library/ARC_AOS_r17_multiarch_function_scaling_v1`.
- Limits: one hierarchical synthetic polynomial task,3 architectures one size each fixed prior-selected lr, K1/2/3 outputs,3 fresh seeds,6000 updates,250-update gate,CPU only; nested targets confound count/identity; NumPy-vs-PyTorch timing confounded; descriptive slopes cannot establish scaling laws or sharing-rate/movement-cost theory; broad R17/H15/final targets NOT_VERIFIED.
