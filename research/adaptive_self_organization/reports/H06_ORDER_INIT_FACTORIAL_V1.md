# H06/R05/R12 order x init factorial v1 - result report

Date: 2026-12-19 (Asia/Tokyo). Prereg: `../preregistration/H06_ORDER_INIT_FACTORIAL_V1.md`; experiment: `../experiments/h06_order_init_factorial_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** **`H06_INIT_DRIVEN_EXPLORATORY`**. Two-way decomposition over 3 W-init seeds x 4 order streams (12 JOINT_10K runs): eta^2_init = 0.861, eta^2_order = 0.011, residual = 0.127. The residual seed variance is dominated by initialization, with minibatch order negligible. Both-val 10/12, epsilon .02 12/12. Parallel replay-based verifier v2 PASS 6/6 max diff 0.

- Interpretation: initialization explains ~86% of the spread, but W0 gross spectral statistics did not predict outcomes, so the relevant init structure lies beyond the singular-value summary (e.g., orientation of W in the readout subspace, or higher-order structure). Single-replicate cells mean residual is confounded with the init x order interaction; more replicates would separate them. Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.
