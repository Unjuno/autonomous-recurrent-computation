# H06/R05/R12 per-step state-series instrumentation v1

Status: **COMPLETE - `H06_PERSTEP_PREDICTOR_NOT_FOUND_EXPLORATORY`. The per-step fingerprint (100 points of [loss, ||W||_F, sv1, sv4, trace, probe output norm/mean]) does not predict the final combined error: the preregistered five-feature set at step 1,000 gives LOO Spearman .442 and LOO R^2 +.271 across 10 seeds (criterion Spearman >= .7). Note the positive R^2 but low rank correlation. Strict both-val 7/10, epsilon .02 9/10; medians A .0035019, B .0013934, combined .0024567; cosAB .212. Parallel replay-based verifier v5 PASS 6/6 max diff 0.**

Interpretation: richer per-step state fingerprints still do not rank-predict seed outcomes; residual seed variance remains unexplained by every instrument tried (W0 spectrum, trajectory stats, subspace angles, sharpness, univariate/multivariate LOO, injected gradient noise, per-step fingerprints). The positive LOO R^2 with low Spearman suggests the linear predictor captures magnitude but not ordering at n=10. Toy proxy only; broad H/R claims NOT_VERIFIED.

Verifier: h06xs_verify_v5.py (parallel replay through the frozen runner, redirected archive; compares fingerprint series, final metrics, checkpoint tensors; ledger 10/3161/3171).
