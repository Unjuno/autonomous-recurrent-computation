# H06/R05/R12 data-order seed replication v1 - result report

Date: 2026-12-19 (Asia/Tokyo). Prereg: `../preregistration/H06_ORDER_REPLICATION_V1.md`; experiment: `../experiments/h06_order_replication_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** **`H06_ORDER_NOT_DRIVEN_EXPLORATORY`**. Fixing W per seed and varying only the minibatch order across four streams gives a mean within-W std of 1.003e-4 versus 4.276e-4 across W at the canonical order (~23%, below the 50% criterion). Minibatch order is not the main driver of residual seed variance. Both-val 8/8 and epsilon .02 8/8 in this seed pair. Parallel replay-based verifier v3 PASS 6/6 max diff 0.

- Interpretation: together with earlier instruments (W0 spectrum, trajectory statistics, subspace angles, sharpness, univariate/multivariate LOO, injected gradient noise, per-step fingerprints), order permutation also fails to reproduce the seed spread; residual variance remains unexplained by all cheap instruments. Two replicates per condition make this exploratory. Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.
