# H06/R05/R12 init-gradient analysis v1 (zero learning) - result report

Date: 2026-12-19. Prereg: `../preregistration/H06_INIT_GRADIENT_V1.md`; experiment: `../experiments/h06_init_gradient_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H06_INIT_GRADIENT_NOT_PREDICTIVE_EXPLORATORY`. At the reconstructed W0 over the 20 records: cos(gA,gB) .615 (best), grad_norm_A .556, grad_norm_B .522, input_frac_B .189, input_frac_A .153, min_angle_gA_gB -.084, readout_frac_B -.035, readout_frac_A -.017. None reaches .7. Independent verifier PASS 6/6; zero new learning (cumulative ledger unchanged 3,203).

- Interpretation: data-dependent gradient geometry at init gives the strongest univariate signals so far (cos .615, norms .52-.56) but still does not meet the predictive criterion. Across all init probes (spectrum, coarse orientation, coordinate alignment, gradient geometry) the measured outcome variance is not captured by cheap W0 statistics; a replicated factorial with more cells or a direct intervention on the gradient-aligned directions is the principled next step. n=20, one task family, descriptive only. Toy proxy; broad H/R targets NOT_VERIFIED.
