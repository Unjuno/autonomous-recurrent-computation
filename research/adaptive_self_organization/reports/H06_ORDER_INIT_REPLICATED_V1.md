# H06/R05/R12 replicated factorial v1 (order x init) - result report

Date: 2026-12-19. Prereg: `../preregistration/H06_ORDER_INIT_REPLICATED_V1.md`; experiment: `../experiments/h06_order_init_replicated_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H06_MIXED_EXPLORATORY`. Variance decomposition (12 runs, 2 W seeds x 3 orders x 2 replicates): eta^2 init 0.462, order 0.016, interaction 0.484, pure noise 0.037. SS: init 3.25e-6, order 1.15e-7, interaction 3.41e-6, pure 2.63e-7, total 7.03e-6. Parallel replay-based verifier v2 PASS 6/6 max diff 0.

- Interpretation: the replicate design resolves the earlier residual: it is dominated by the init x order interaction (.484) rather than by pure noise (.037). The init effect is therefore order-conditional at the cell level (different W seeds respond differently to different minibatch orders), which explains why single-factor probes (W0 statistics, order alone) each captured only part. Any mechanistic account of the initialization effect must be conditional on the optimization path. 2 W seeds x 3 orders x 2 replicates is still small; the interaction estimate is coarse. Toy proxy; broad H/R targets NOT_VERIFIED.
