# Adaptive matrix-free reward selection (2026-12-14)

The ARC architecture, fixed readout, activation and BPTT+Adam are unchanged. This study changes reward-time selection only. Full scripts, checks, saved weights and histories are in the separately retained ARC_REWARD_ADAPTIVE_20261214.zip, SHA-256 007ef20575f21a42b297e42caf3203ba4a0a6b3d1f12bb4e1198fb7be7dbe855. The archive is not hosted in this repository.

## Error bounds and candidate selection

Let M be a fixed symmetric PSD residual kernel, e0 the initial residual, Q the Krylov basis, H a symmetric tridiagonal projected generator, u=Q^T e0, z(s)=Q exp(-s H)u and R=M Q-Q H. All variables are dimensionless; the nonnegative horizon s absorbs the gradient-flow factor 2. The reference is e(s)=exp(-s M)e0. Variation of constants for the defect z'+Mz=R exp(-sH)u and the contraction of exp(-sM) give

||e(s)-z(s)|| <= ||e0-Q u|| + integral_0^s ||R exp(-v H)u|| dv.

For H=V diag(l) V^T and c=V^T u, the integral is bounded by sum_i ||R V_i|| |c_i| f_s(l_i), where f_s(l)=(1-exp(-s*l))/l, extended continuously to s at zero. A sharper optional bound splits off the last defect column: for a symmetric tridiagonal H with nonnegative off-diagonals, conjugating -H by the alternating-sign diagonal matrix gives nonnegative off-diagonals, so the (last,first) entry of exp(-sH) has a constant sign. Its scalar contribution can therefore be integrated before taking the absolute value; other columns and any mismatch of u from the first basis direction remain bounded separately.

For B inputs and K teachers, the residual is weighted by sqrt(iv/(B*K)), iv=1/target variance. The score is S(e)=||e||^2+K*max_k ||e[:,k]||^2. Each norm differs from its approximate value by at most the residual error bound, and true norms cannot exceed ||e0||. This gives candidate score intervals [L_i,U_i]. Eliminate i only when L_i>min_j U_j. Choosing b minimizing U gives regret S_b-min_i S_i <= U_b-min_i L_i, with zero regret if only one candidate survives. Priority refinement evaluates the incumbent and closest lower-bound challenger, increasing rank by 2 or 4. The tolerance is relative to max(1e-12,min_i S(e0_i)), not the final score.

The derivation is exact-arithmetic only. FP64 evaluation has a heuristic guard; it is not rigorously rounded interval arithmetic. A certificate is conditional on the fixed surrogate horizon and candidate set, not actual nonlinear learning or trace estimation.

## Diagnostic results

N14/28/56/128, FP64, H16, eight teachers, two initial input variables, probe B16. Three initial seeds per width and checkpoints 0/128 known-time Adam updates. Development seeds90..92, data seed826418; confirmation seeds93..95, data seed826419. Explicit weighted Jacobian/eigendecomposition is an audit reference only. The common horizon is 1/max(1e-12,1e-4 max candidate trace).

| Method | Development correct /24 | Products | Confirmation correct /24 | Products |
|---|---:|---:|---:|---:|
| Rank32 |24|2304|24|2304|
| Round-based adaptive .001 |24|2168|24|2088|
| Priority step4 |23|2000|22|1880|
| Priority step2 |23|1938|23|1824|
| Priority step4 cap48 |8|1152|8|1152|

Confirmation priority2: 24/24 within tolerance, 18/24 unique interval separations, maximum observed normalized regret 4.92604e-5, maximum bound 0.000988006. Product reduction 20.83% versus rank32; median candidate evaluation time 0.05219s versus 0.04584s, so no wall-time speedup is established. Initial round-based exact audit: 24/24 correct, 2200 products. The priority scheme was developed after this audit and evaluated on fresh confirmation states.

Trace estimation with eight shared all-time Rademacher JVPs: median relative error of the maximum trace 7.82%, 90th percentile 26.08%, and the exact best candidate changes in 2/24 states due solely to horizon estimation. Conditional on the estimated horizon the capped adaptive method selects 23/24; against the original horizon reference it selects 21/24. No unconditional horizon accuracy guarantee.

## Matched MAC-proxy learning pilot

Fresh seeds96..98, split seed826420; width14/28/56; B32, probe16, H16, K8, FP64, Adam lr=.001, clip1, block128. Train4096, probe512, calibration2048, test2048. Compare known fixed times, current reassignment, rank32 flow and priority2 flow. Both flow variants use the same three-candidate generator, eight Rademacher trace probes, and estimated horizon. Priority2 cap is 32 products per candidate on average, tolerance .001. Use flow for first 75% budget when feasible, then reassignment. At the cap, unresolved choices are selected by minimum upper bound without claiming certification.

Budget 2048 update-equivalent dense MAC proxy: training 3 B H N^2; probe forward Bprobe H N^2; each JVP or VJP 2 Bprobe H N^2. All evaluated candidates and trace probes charged. Assignment, orthogonalization, small eigensolves, activations and optimizer overhead excluded; reassign implementation generates unused alternatives. Not exact FLOP or wall-time matching. Calibration does not use test labels.

| N | Fixed all-hit | Reassign | Rank32 | Priority2 | Fixed mean NMSE | Priority2 mean NMSE |
|---:|---:|---:|---:|---:|---:|---:|
|14|.021973|.065918|.082520|.073242|.051876|.060110|
|28|.856445|.184570|.390137|.410645|.002575|.009028|
|56|.961426|.917480|.935059|.965820|.001667|.000985|

Medians of three seeds; all-hit means all eight absolute errors <=.025. Strict success requires every teacher NMSE<=.001: 0/36 runs including fixed. At width56 priority2 beats fixed mean NMSE on two of three paired seeds. No statistically established superiority. Priority2 uses 5948 products across 82 flow decisions (72.54/decision) vs rank32 6848 across 73 (93.81/decision), and accepts 14225 vs 13650 Adam updates across nine runs each. 76/82 decisions interval-separated and 79/82 within tolerance, conditional on estimated horizon. Larger learning widths and input dimensions are not tested here.

## Verification and limitations

1008 score interval checks, 648 residual checks, no observed violations at numerical tolerance 1e-9; independent priority audit covers 48 states with no observed violations. Independent re-evaluation: 36 saved models, 147456 calibration/test input-model pairs; maximum NMSE discrepancy 1.249e-16, calibration objective gap, all-hit difference, success mismatch, exact input overlap, budget excess and reconstruction discrepancy all zero. Nine paired initial conditions match exactly. No independent rerun of training or formal floating-point certificate claimed.

CPU AMD EPYC 9V74, Python3.13.5, NumPy2.3.5, SciPy1.17.0, pandas2.2.3, OpenBLAS0.3.30 one thread, three worker processes, clock unmeasured. Initial streaming launch unsupported; synchronous batches completed. Empty optional fields triggered harmless summary warnings.

Next: reduce the *number* of expensive evaluations, not only products per evaluation. Compare cheap screening with abstention/fallback under measured compute; validate whether the surrogate predicts durable learning benefit independently from its approximation accuracy. No architecture additions, large-scale learning claim, or universal optimality result.
