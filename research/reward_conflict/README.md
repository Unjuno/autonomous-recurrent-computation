# Reward conflict, tangent time selection and scaling pilot

2026-12-14. The model architecture is unchanged. 480 complete micro runs across 80 paired conditions (10 fixed sparse topologies, 8 new seeds, 6 policies); 75 comparable dense runs (5 configurations, 3 seeds, 5 policies). One additional width128 fixed run completed before the execution timeout; 556 saved models total, 555 in complete comparison cells.

## Mathematical result

All quantities are dimensionless. Let K be the teacher count, P the adjustable parameter count, g_k the P-dimensional gradient of teacher k at its selected internal time, D a positive diagonal frozen preconditioner, s_k>0 an error normalization, and alpha the reward coefficient vector on the probability simplex. A[k,j]=g_k^T D g_j/s_k. Maximize z subject to A alpha>=z*1, alpha>=0, sum(alpha)=1. This is an exact local maximin linear program, up to numerical solver tolerance. A positive optimum guarantees strict first-order decrease of all assigned teacher losses for sufficiently small steps in this smooth, frozen-preconditioner model. It is not a global convergence guarantee or an exact model of Adam.

The tangent alternative instead estimates how well the current teacher-time assignments can fit under a common local parameter perturbation. Let e_k be the B-dimensional residual vector, J_k the B-by-P output Jacobian for teacher k's assigned time, v_k>0 the training target variance, delta a hypothetical P-dimensional change and lambda>0 a scalar regularizer. The quadratic surrogate is
Q(delta)=sum_k ||e_k+J_k delta||^2/(BK v_k)+lambda||delta||^2.
With H=sum_k J_k^T J_k/(BK v_k), b=sum_k J_k^T e_k/(BK v_k), c=sum_k ||e_k||^2/(BK v_k), the unique minimizer is
delta*=-(H+lambda I)^(-1)b and Q_min=c-b^T(H+lambda I)^(-1)b.
The proof follows by completing the square; H+lambda I is positive definite. This is an exact ridge least-squares solution for a local model, not an exact nonlinear or mean+max optimum. Rank assignments by the predicted mean+max residual at delta*, including ridge penalty, and transition to actual error as the compute budget is consumed. Do not apply delta* to the network: only select the reward times, then use ordinary Adam and one direct loss point per teacher. The dense low-rank approximation projects onto at most four orthonormal probe-gradient directions and considers three assignments, so it is not equivalent to the full tangent search.

## Results

Micro: H6, FP64, batch32, probe64, Adam lr=.003, eight seeds40..47, data seed826413, 4096 BPTT-equivalent budget. Success requires all test teacher NMSE<=.001 after calibration. J=mean+max NMSE.

| Policy | Success / 80 | Median J |
|---|---:|---:|
| Fixed known times | 40 | .001720 |
| Reassignment | 20 | .275023 |
| Local fair LP | 17 | .605004 |
| LP + stagnation rescue | 18 | .498802 |
| Shared tangent | 31 | .060119 |
| Tangent + zero-gradient escape | 29 | .075064 |

Tangent versus reassignment: 13 improved and 2 regressed paired success classifications; test J lower in 43/80. Versus fixed: 1 improved, 10 regressed. It misses the predefined exploratory fixed-minus-10pp gate by one trial. The tangent extension reused the same split after examining A/B results, and requires independent confirmation. Different tasks/topologies across edge counts confound causal parameter scaling. Fair LP does not improve the unknown-time baseline, and dense low-rank does not consistently preserve the micro tangent improvement.

Dense: H16, 8 teachers, FP32 states/weights, readout/score may be FP64, batch32, probe64, Adam lr=.001, 2048 update-equivalent budget, seeds10..12, data seed826414. All-hit (all absolute errors<=.025) medians across 3 seeds:

| Width | Input dim | Fixed | Reassign | Fair | Rescue | Lowrank |
|---:|---:|---:|---:|---:|---:|---:|
|14|2|4.83%|1.71%|1.03%|1.37%|2.00%|
|28|2|70.17%|17.77%|2.34%|2.39%|22.12%|
|56|2|92.09%|64.70%|2.64%|1.46%|23.68%|
|56|4|60.84%|36.18%|0.39%|3.08%|22.56%|
|56|8|7.76%|7.37%|0.59%|1.56%|6.15%|

For d>2, teacher functions are averaged across input pairs, so task complexity also changes. The single completed width128 fixed result (seed10, 69.68% all-hit, mean NMSE .00650661) is excluded from comparative summaries due to timeout. Do not claim superiority or completed large-scale confirmation.

## Verification and limitations

CPU AMD EPYC 9V74, Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, Numba 0.65.1, four worker processes, clock unmeasured. Scripts request one BLAS thread; verification's actual threadpool snapshot reports 5 for NumPy and 1 for SciPy. Budget matches approximate MAC/edge traversal equivalents, including rejected updates and selection costs, not elapsed time. Some optimizer and solver overhead is not counted.

100 independent two-teacher LP checks: max normalized objective gap 1.67e-16. Weighted BPTT check: max absolute discrepancy 8.53e-14. Independent final evaluation: 480 sparse and 76 dense models, 1,423,360 calibration/test input-model pairs. Sparse NMSE discrepancy 0, dense max 8.46e-8; calibration objective gaps, all-hit discrepancies, success classification differences and budget exceedances all 0. 96 paired initial conditions match exactly; zero exact overlap between data splits.

The original ZIP contains all scripts, run histories, weights, plans and verification artifacts. This repository publishes selected standalone algorithms and summaries rather than the full training archive. No NLP, causal circuit reuse, statistically established superiority, or reliable large-scale reward optimizer has been demonstrated. Next priority: validate the local surrogate's predictions against actual learning progress, reduce selection cost, and repeat the micro gate on fresh splits/seeds before large-scale runs.
