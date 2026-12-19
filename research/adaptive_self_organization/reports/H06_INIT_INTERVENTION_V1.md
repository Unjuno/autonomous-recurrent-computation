# H06/R05/R12 init-intervention v1 - result report

Date: 2026-12-19. Prereg: `../preregistration/H06_INIT_INTERVENTION_V1.md`; experiment: `../experiments/h06_init_intervention_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H06_ALIGNMENT_NOT_CAUSAL_EXPLORATORY`. Medians: ALIGN_PLUS 0.00275491, BASE 0.0025508, RANDOM_PLUS 0.00231867; the aligned intervention is not better than base or random. Eta^2 seed 0.448, variant 0.181, residual 0.371. Both-val 11/12, epsilon .02 12/12. Parallel replay-based verifier PASS 6/6 max diff 0.

- Interpretation: rotating W0 toward the task-gradient subspace does not causally improve learning; combined with the non-predictive alignment analyses, the init effect is not carried by this coarse gradient geometry. A finer causal handle (e.g. per-direction interventions or replicated cells) is needed. Single alpha, 3 seeds, single replicate cells - exploratory. Toy proxy; broad H/R targets NOT_VERIFIED.
