# R17/H15 multi-architecture function-count acquisition-scaling pilot v1

Status: **COMPLETE — `R17_ARCH_FUNCTION_COUNT_ACQUISITION_NOT_SUPPORTED`; all9 architecture×K configs pass3/3 final test, but function_count_monotone fails because Transformer K1 median first-gate1000 > K2/K3 750; independent verifier v3 PASS 6/6 (full trajectory replay).** New learning attempts **27** (3 architectures×K1/2/3×3 fresh seeds); cumulative ledger **2,216** under user-authorized no-fixed-cap phase.

Fresh data seed2026127800, model seeds2026127801–7803. Base targets `[0.5u²,0.5uv,0.5u³]`; for K=1/2/3 acquire first K targets at active times `[1]`,`[1,3]`,`[1,3,5]`. Raw uniform[-1,1]^2 train2048/val512/test2048; horizon6,batch32,6000 updates,clip1.0,validation eval every250,gate all K output NMSE≤0.01,CPU single thread. Model sizes/lrs fixed from prior H15: ARC_N28 lr0.001; GRU_H16 lr0.003; TF2L_D16 lr0.003. 27 runs all `ok`, censored0.

## Results (medians over3 seeds)

| Architecture (params/MAC) | K | Test pass | First-gate median update | Median final test mean NMSE | CPU s |
|---|---:|---:|---:|---:|---:|
| ARC_N28 (1,008/4,704) | 1 | 3/3 | 500 | 0.00000650 | 4.09 |
| ARC_N28 | 2 | 3/3 | 750 | 0.00010313 | 4.03 |
| ARC_N28 | 3 | 3/3 | 750 | 0.00011051 | 4.00 |
| GRU_H16 (977/5,235) | 1 | 3/3 | 250 | 0.00004517 | 11.17 |
| GRU_H16 | 2 | 3/3 | 500 | 0.00023051 | 11.23 |
| GRU_H16 | 3 | 3/3 | 500 | 0.00069676 | 11.23 |
| TF2L_D16 (4,609/24,816) | 1 | 3/3 | 1000 | 0.00125403 | 22.72 |
| TF2L_D16 | 2 | 3/3 | 750 | 0.00038691 | 23.00 |
| TF2L_D16 | 3 | 3/3 | 750 | 0.00077517 | 22.48 |

- Frozen criteria: `quality_all_configs` all9 final test pass3/3 **true**; `function_count_monotone` median first-gate nondecreasing K1→2→3 per architecture: ARC 500≤750≤750 true, GRU 250≤500≤500 true, **TF 1000≤750≤750 false** → overall **`R17_ARCH_FUNCTION_COUNT_ACQUISITION_NOT_SUPPORTED`**.
- **Transformer anomaly:** TF2L_D16 K1 was slower to gate (median1000) and worse final test mean .001254 than K2 (.000387,750) and K3 (.000775,750); K2 actually best final TF NMSE. This contradicts a simple "more functions cost more updates" trend and is confounded by nested targets/identity, single fixed lr0.003, optimization variance at coarse250-update gate resolution. ARC and GRU show monotone nondecreasing first-gate medians with K.
- **Cross-architecture at K=3 (descriptive):** GRU_H16 fastest median first-gate500 vs ARC/TF750; ARC_N28 best final test mean .0001105 vs GRU .0006968 vs TF .0007752; params ARC1008, GRU977, TF4609; MAC ARC4704, GRU5235, TF24816; CPU4.0/11.2/22.5s (NumPy-vs-PyTorch timing confounded). No broad architecture-superiority or scaling-law claim.
- Slopes log first-gate vs logK: ARC .3923, GRU .6707, TF −.2784. All runs final pass3/3 at6000 even though early gating differs.
- **Preserved failures:** frozen v1 runner completed9 ARC runs then crashed on first GRU evaluation because torch K-sliced outputs were re-indexed by active-time indices (`attempt1_runner_error.txt`); frozen v1 unchanged, `h17m_runner_v2.py` fixed `nmse_cols` and reused9 ARC records, completing18 torch runs. Verifier v2 crashed on list-vs-float `fv <= gate` (`attempt2_verify_error.txt`); v3 fixed comparison via `np.asarray` and passed6/6 on full replay.

## Verification and limits

Independent verifier `h17m_verify_v3.py`: **PASS 6/6**. Pre-run manifest10 text files + dataset SHA256 `60559abd743f6f0b0e462a0f9215707cf78d51127dc4ffd4d8704701ac4774a9`; archive55 files /701,867 bytes full-hash checked (data1, records27, checkpoints27);27-run grid all `ok`; verifier independently replays all27 full6000-update trajectories from seeds/masked minibatch RNG, matches histories/val-pass/first_gate, final checkpoints max diff0, final val/test NMSE/pass max diff0; params/MAC, summary, criteria, slopes, K=3 cross-architecture stats, verdict and ledger(27 new, prior2189, cumulative2216) recomputed. Limits: one hierarchical synthetic polynomial task,3 architectures at one size each with fixed prior-selected lr, K1/2/3 outputs,3 fresh seeds,6000 updates,250-update gate, CPU only; nested targets confound K with identity/difficulty; NumPy-vs-PyTorch timing confounded; descriptive slopes cannot establish scaling laws or sharing-rate/movement-cost theory; broad R17/H15/final targets remain NOT_VERIFIED.
