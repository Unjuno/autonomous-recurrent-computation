# H06/R05/R12 order-conditional init intervention v1 - result report

Date: 2026-12-19. Prereg: `../preregistration/H06_ORDER_COND_INTERVENTION_V1.md`; experiment: `../experiments/h06_order_cond_intervention_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H06_ORDER_COND_ALIGNMENT_CAUSAL_EXPLORATORY`. Order-conditional alignment medians: order1 base 0.00194117 / align 0.00178965 / rand 0.00202447 (causal true); order2 base 0.00218965 / align 0.00182196 / rand 0.00241922 (causal true). Replay-based verifier v2 PASS 6/6 max diff 0.

- Interpretation: rotating W0 along the task-gradient subspace computed under the *same minibatch order* used for training improved median combined error over both the unmodified and random-direction controls, in both order streams. The earlier rotation using the full training set was not causal, so the effect is order-consistent alignment: the useful init direction depends on the optimisation path. It is a single alpha (0.5), two W seeds and two orders with one replicate per cell - exploratory, and it does not identify the full structure of the init x order interaction. Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.
- Next: replicate with more seeds, alpha sweep, and per-direction (rank-one) interventions; test whether the aligned subspace predicts per-seed outcomes.
