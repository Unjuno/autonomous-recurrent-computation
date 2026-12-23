# Finite precision in ARC signal retention (2026-12-23 JST)

Follow-up to SIGNAL_RESULTS.md. No changes to original ARC, no additional training or GPU. 40 byte-matched prior learned models, each with 512 new examples, plus the 14-state 3-pair analytic witness with 2048 examples. 120 updates. CPU AMD EPYC 9V74, NumPy 2.3.5, one BLAS/OMP thread, clock unmeasured. Readout promotes to FP64 in the original core for FP16 and FP32 states; the subtraction uses the state dtype. Accumulator internals are backend-dependent and not claimed. Longdouble reference has 64 significand bits (FP64 has 53), uses original FP64 stored W and inputs, same core including FP64 sqrt2 constant. It is a higher-precision reference, not exact arithmetic. No noise added. All models and test data are regenerable via prior signal_check.py and this precision_check.py.

## Theory
Dimensionless: F(h)=phi(Wh), approximate execution hhat[t+1]=F(hhat[t])+eta[t] where eta includes all effects of arithmetic and W quantization relative to the reference W. e[t]=hhat[t]-h[t]. The maximum scalar derivative of the fixed phi is 1.5 (central derivative 1+z, two tails decline in magnitude away from joins). By the mean value theorem applied coordinatewise, ||F(a)-F(b)||2 <= L||a-b||2 with L=1.5||W||2. Therefore ||e[t+1]||2 <= L||e[t]||2+||eta[t]||2. Iteration gives ||e[T]||2 <= L^T||e[0]||2 + sum_{t=0}^{T-1} L^(T-1-t)||eta[t]||2. For ||eta||<=epsilon, geometric sum is epsilon*T if L=1, epsilon*(L^T-1)/(L-1) otherwise. Fixed readout r has unit norm, so exact readout error <= state error norm, with an additional rounding term for actual readout. This upper bound can be loose. Local tangent J[t]=diag(phi'(Wh[t]))W, and first order weight perturbation enters through diag(phi'(Wh[t])) DeltaW h[t]. One shared weight perturbation operates at every time, can reinforce or cancel. Products of time-varying Jacobians are more informative than W eigenvalues alone. Strong contraction of all directions also contracts differences encoding useful inputs; a robust model needs to retain useful directions for the required horizon and suppress unwanted perturbations. Exact injectivity alone does not imply numerical recoverability.

## Ring witness
Max signal deviation vs original real-valued input after 120 steps: FP64 2.776e-17, FP32 4.422e-8, FP16 .00035558, W16_H32 4.422e-8. Square output RMS on first and last square equal within reported precision: FP64 3.39538e-17, FP32 1.57441e-8, FP16 .000120958, W16_H32 .0000119172. Max square output absolute error over 40 returns FP64 1.523e-16, FP32 6.831e-8, FP16 .00042938, W16_H32 .0000266901. Quartic max errors in precision_ring.csv. Rounding does not cause unbounded accumulation in this particular finite test.

## Learned models
All 40 pass both trained output thresholds (NMSE <=.01), even in FP16 states. Much longer horizons are extrapolation from 3-step training; reference trajectory discrepancies are not task NMSE.

Independent squares, output deviation RMS median [min,max] vs full longdouble reference:
|format|t3|t48|t120|
|--|--|--|--|
|FP64|6.06e-17 [4.24e-17,9.15e-17]|5.984e-16 [2.99e-17,2.20e-15]|3.724e-16 [1.17e-18,1.97e-14]|
|FP32|3.504e-8 [2.70e-8,5.31e-8]|3.609e-7 [2.11e-8,1.24e-6]|2.415e-7 [6.36e-10,3.66e-5]|
|FP16|.0001698 [.000139,.000236]|.001680 [.000070,.00816]|.001293 [3.56e-6,.0856]|
|W16_H32|.00006574 [9.14e-6,.000169]|.001046 [4.34e-5,.00871]|.001287 [2.50e-6,.0857]|

Square/fourth model t120 FP16 median .0003687 [2.32e-8,.0784]. Mixed format t120 median .0002249 [3.23e-13,.0777]. In independent squares mixed t120, median arithmetic-only output RMS relative to same-rounded-weight/input longdouble .0000001781, quantization-only median .001287. Raising state precision alone did not remove the effect of the rounded W. Medians of the components are not additive; decomposition uses paired vectors before norms.

H: long horizon output drift depends on numerical precision and learned dynamics. T: matched 40 models, fixed samples, ring witness, reference of greater precision, 120 steps. D: precision sensitivity observed; inevitable monotonically growing rounding drift contradicted by ring and nonmonotonic median, all short task tests pass; practical long-horizon quality UNCERTAIN. C: the long outputs are not trained; shrinkage can also reduce drift while destroying useful signals; lower precision changes W itself, not just arithmetic. U: no GPU, precision backend, reference not exact, finite sample, learned seeds and task family reused, no controlled independent new training. 
