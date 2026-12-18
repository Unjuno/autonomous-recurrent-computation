# H06/R05/R12 order x init factorial v1

Status: **COMPLETE - `H06_INIT_DRIVEN_EXPLORATORY`. A two-way design (3 W-init seeds x 4 minibatch-order streams, 12 runs) decomposes the variance of final combined error as eta^2_init = 0.861, eta^2_order = 0.011, residual = 0.127. So the residual seed variance is dominated by the INITIALIZATION (86%), with minibatch order contributing ~1% and 13% residual (single-replicate cells, so residual is confounded with the interaction). Combined with the earlier finding that W0 gross spectrum does not predict outcomes, the init effect must come from aspects of W0 not captured by its singular-value statistics. Both-val 10/12, epsilon .02 12/12. Parallel replay-based verifier v2 PASS 6/6 max diff 0.**

JOINT_10K, width14, W seeds 2026133701-3703, order offsets (k-1)*7919. Single replicate per cell; exploratory.
