# Idealized precision during training: 75-run pilot (2026-12-23 JST)
Controlled follow-up to PRECISION_RESULTS.md on five fresh matched seeds and three horizons. Plan IDEAL_TRAIN_PLAN.md fixed before fitting. Code ideal_train.py. State width 14, same shared W, fixed original activation and readout, one input. No architecture modification. Reference analytic ring known to realize all target times; max absolute error 1.3877787807814457e-16 in FP64 across each timing program. Training: B32, 120 GN attempts, 5 seeds each, 75 new fits. Validation and test distinct. Master W and solve/loss/time accumulation of Jacobian FP64, only recurrence and local reverse-mode arithmetic lower or higher precision; readout dtype now explicitly state dtype in this experiment, unlike reference promotion in PRECISION_RESULTS. Surrogate gradients evaluate smooth activation (not exact differentiation of rounding). No GPU. NumPy 2.3.5, longdouble 64 significand bits, FP64 53, AMD EPYC 9V74, OpenBLAS 0.3.30 one thread, clock unmeasured. See environment, summary, runs, histories and initial gain CSV. Per-file checksums included. Weights reproducible from seed and exact implementation, raw W hashes stored; initial and final weight arrays are included as ideal_weights.npz.b64 (base64-decode to NPZ; verify raw SHA-256 of each final array against runs CSV).

## Results
All 75 training runs passed test NMSE <=.01 for both outputs whether evaluated FP64 or FP16. All modes have identical medians of first observed validation pass attempts at each horizon (20,20,40 respectively), measured every 10 attempts. No nonfinite linearizations/candidates recorded. Stop fixed at 120, so actual training cost differs from first-observed pass.

Median worst-output test NMSE, evaluated FP64:
|end|FP16 rollout|FP32|FP64|longdouble|FP64->FP16|
|--:|--:|--:|--:|--:|--:|
|4|6.881e-5|7.485e-7|7.506e-7|7.506e-7|2.717e-5|
|13|1.046e-4|5.456e-6|1.405e-5|1.405e-5|5.969e-5|
|25|2.755e-4|4.950e-5|1.310e-4|1.310e-4|1.725e-4|

25-step FP16 deployment test (worst-output NMSE, 5 seeds):
|training rollout|median|range|median CPU fitting seconds|
|--|--:|--:|--:|
|FP16|1.782e-4|9.484e-5–1.365e-3|1.0423|
|FP32|4.479e-4|1.304e-4–3.104e-3|0.2631|
|FP64|5.220e-4|8.161e-5–5.957e-3|0.2932|
|longdouble|5.220e-4|8.161e-5–4.691e-3|0.8771|
|FP64->FP16|1.977e-4|1.071e-4–3.410e-3|0.6476|

CPU timings include training and validation, exclude terminal test. CPU FP16 is not a GPU Tensor Core benchmark. Runtime of all fits and controls 30.68s. High precision improves some final FP64-evaluated errors, but does not improve median first pass, all conditions have 5/5 success, and extension beyond FP64 has no median improvement. FP16 deployment error not improved by high-precision warmup relative to FP16 throughout in this pilot. With only 5 seeds no general significance claim.

## Initial-state sensitivity
For the actual chosen input placement x0=u,x1=-u,x8=v, initialize tangent to dx/d(u,v). Propagate tangent J_t A_t where J_t=diag(phi'(Wh_t)) W. At t25, per-seed maximum singular-value median over 512 examples ranged 1.274–3.942; max observed 264.527 (seed1302). Input placement operator norm sqrt2, so max observed local gain relative to this norm about 187.0. This is finite-time sensitivity of the initial random model, not proof of asymptotic chaos. It exists even in the ideal real-valued dynamics. Numerical accuracy reduces local perturbation size, not the actual Jacobian products.

H: reduced rounding during training improves acquisition of long-horizon tasks. T: 75 new matched 120-attempt fits, 5 seeds, fixed quality threshold and exact witnesses. D: median candidate-count advantage not supported at any horizon, all pass; high precision final accuracy improvement relative to FP16 in canonical evaluation is descriptive, not a speed advantage; precision curriculum not superior on FP16 deployment in this pilot. C: optimization geometry and task difficulty; gradient errors from actual dynamical amplification even in ideal arithmetic; rounded-forward surrogate gradient; stable ring tasks may be easier than irregular trajectories. U: 5 seeds, only smooth scalar teacher, master solve FP64 even in FP16 condition, no fully extended-precision linear solver, CPU backend, no comparison to different optimizers or GPU, no asymptotic Lyapunov calculation.
