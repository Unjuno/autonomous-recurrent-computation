# H06/R05/R12 order x init replicated v2 - result report

Date: 2026-12-19. Prereg: `../preregistration/H06_ORDER_INIT_REPLICATED_V2.md`; experiment: `../experiments/h06_order_init_replicated_v2/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H06_MIXED_EXPLORATORY`. Variance decomposition over 4 W seeds x 3 order streams x 2 replicates (24 runs): eta^2 init 0.448, order 0.004, interaction 0.492, pure replicate noise 0.057. Both-val 15/24, epsilon .02 24/24. Parallel replay-based verifier v3 PASS 6/6 max diff 0.

- Interpretation: doubling the W-seed count reproduces v1's picture (init ~ interaction >> pure noise >> order). The init effect is order-conditional; the pure replicate error is small, so the interaction is a genuine structure, not measurement noise. Still no mechanistic identification of the structure; next steps are order-conditional per-direction interventions or a data-dependent init measure that includes the optimisation path. Toy proxy; broad H/R targets NOT_VERIFIED.
