# Reward calibration and finite-time flow (2026-12-14)

The ARC architecture, fixed IO, activation, sparse topologies and BPTT+Adam are unchanged. All new methods select reward times only. The original reproducibility bundle is ARC_REWARD_CALIBRATION_20261214.zip, SHA-256 954a7115cdbf76e3875bff0e18a6889a958598f268190dcb015b163051716e0e. Full scripts, weights, audit trajectories and checks are in that separate archive; it is not a repository download.

## Micro learning results

Ten historical analytic tasks, 1–10 independent adjustable edges, H6, FP64, B32, probe64, Adam lr=.003, compute ceiling 4096 approximate update-equivalent edge passes/MACs. Eight paired initializations per task/method, separate train/probe/calibration/test. Initial magnitudes use reference weight scales, not signs. Success requires every calibrated test teacher NMSE<=.001. J=mean+max teacher NMSE.

Fresh split seed826415, initial seeds60..67, 400 runs:

| Policy | Success /80 | Median J | Median accepted updates |
|---|---:|---:|---:|
| Fixed known times |36|.003157|4096|
| Reassignment |13|.524025|4000|
| Prior shared tangent |28|.090656|2672|
| Actual first Adam ray |19|.546666|2288|
| 16-step selection / 128-step commitment |15|.305317|3200|

The prior tangent meets the exploratory fixed-minus-8-success gate exactly. New policies do not. In 320 states sampled from reassignment trajectories at 0,128,512,1536 updates, 2176 candidate actions are evaluated at 1,16,64 actual updates on a separate diagnostic probe slice. The median absolute score prediction error (normalized by initial assigned J) for extrapolating the exact first Adam step is 5.3137e-6, .0675924, .2355531; 90th percentiles .000203109, .427666, 2.29275. Best-of-sampled-candidates hit rate after 16 updates: ray84.375%, current79.0625%, tangent38.75%. After 64: ray69.375%, current62.8125%, tangent53.75%. Short-term prediction and final training success are different objectives. These correlated audit states are not all independent or drawn from every policy.

Follow-up specified after the initial results, with fresh split seed826416 and initial seeds68..75, 480 runs:

| Policy | Success /80 | Median J | Median accepted updates |
|---|---:|---:|---:|
| Fixed |31|.006766|4096|
| Reassignment |13|.871849|4000|
| Tangent32 |23|.142295|2672|
| Tangent128 |21|.096364|3456|
| Finite-time flow128 |23|.116179|3072|
| Frozen-Adam flow128 |24|.116179|3072|

Frozen-Adam flow vs reassignment: 11 improved, 0 regressed paired success classifications. Vs tangent32: 3 improved, 2 regressed. Vs fixed: 2 improved, 9 regressed. This passes the operational gate, not a statistical equivalence test. No superiority to tangent is established. Different targets and topologies across P preclude a causal parameter scaling claim.

## Theory

All quantities are dimensionless. J is the residual Jacobian weighted by sqrt(iv[k]/(B*K)); e0 the corresponding residual; delta a virtual parameter displacement; D a fixed positive diagonal preconditioner. e=e0+J delta and the mean loss ||e||^2 yield d(delta)/d(tau)=-2D J^T e. Thus de/d(tau)=-2 J D J^T e and e(tau)=exp(-2 tau J D J^T)e0. This solves the frozen linearized gradient flow, not the actual nonlinear Adam trajectory. In transformed parameter coordinates A=(J sqrt(D))^T(J sqrt(D)), b=(J sqrt(D))^T e0, the displacement filter is -(1-exp(-2 tau A))/A applied to b, with the zero-eigenvalue limit 2 tau. The implementation uses 2 tau=1/lambda, lambda=1e-4 max weighted per-time transformed Gram trace (floor 1e-12), and fades the predicted score to actual score by 75% budget. Ranking by mean+max at the mean-flow solution is a heuristic, not an exact mean+max optimizer. Virtual corrections are never applied to W.

For an exact first Adam displacement d, a quadratic tangent along q*d has mean loss c+2q*b^T*d+q^2*d^T*H*d. The optimal q on [0,block] is the clipped ratio -b^T*d/(d^T*H*d), with the linear/constant limiting cases. Straight-ray extrapolation is not exact after the first update. Selection/commit uses up to three deduplicated assignments with a 16-update trial followed by 112 additional updates of the selected action.

## Matrix-free scaling diagnostic

The residual kernel M=J D J^T is applied by a VJP, diagonal preconditioning and a JVP, without materializing J or M. Reorthogonalized Krylov projection approximates the exponential action. Diagnostic only: N14/28/56, seeds80..82, 0 or 128 known-time Adam updates, FP64, H16, B16, 8 teachers, two input variables, data seed826417. Three candidate assignments per state (current and two forbidden-time alternatives). Explicit weighted-J VJP rows provide the exact reference only for verification. Both reference and approximation use the same exact trace-derived horizon (maximum candidate kernel trace, a different scale from per-time trace above); a practical trace estimator is not implemented. Across 18 states and 54 candidate cases per rank:

| Rank | Correct candidate /18 | Median score error / initial score |
|---:|---:|---:|
|4|7|.145072|
|8|8|.145036|
|16|13|.045358|
|32|18|.000004818|

Rank32 requires 32 kernel products per candidate, one JVP and VJP each, plus caching and orthogonalization. It is not necessarily cheap. This is approximate-surrogate accuracy, not dense training performance. No new dense training sweep was completed in this study. Next: adaptive-rank error control, scalable trace estimation, and matched-compute dense comparisons. No architecture additions.

## Verification and limitations

All 880 sparse models were independently re-evaluated with the original 14-state implementation on 2,252,800 calibration/test input-model pairs. NMSE discrepancy, assignment gap, success mismatch, budget excess and exact split overlap all zero. Paired initial weights exactly equal within 160 task-seed conditions. 120 Adam displacement checks max abs error1.1254e-16; 20/20 prior tangent choices match; ray grid objective gap0; 50 dual-flow identity checks relative error8.96e-13. Dense adjoint discrepancy3.38e-14, kernel action1.66e-15, full-rank residual7.62e-14. First audit serialization failed on numpy bool, corrected and fully rerun. Initial streaming launch unsupported; synchronous batches completed.

CPU AMD EPYC9V74, Python3.13.5, NumPy2.3.5, SciPy1.17.0, Numba0.65.1, 4 workers, clock unmeasured. Scripts request one BLAS thread; environment snapshot showed NumPy5/SciPy1. Budget matches approximate edge-pass/MAC costs (including discarded candidates and algebra proxy), not wall-time or exact FLOPs. Paired tests are unadjusted for multiplicity and descriptive across heterogeneous tasks. No universal optimizer or empirical scaling law is established.
