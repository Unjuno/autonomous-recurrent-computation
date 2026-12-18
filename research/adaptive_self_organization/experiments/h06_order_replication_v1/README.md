# H06/R05/R12 data-order seed replication v1

Status: **COMPLETE - `H06_ORDER_NOT_DRIVEN_EXPLORATORY`. With the initial W fixed per seed and only the minibatch order permuted (4 order streams), the within-W order spread of combined error averages 1.003e-4 versus an across-W spread of 4.276e-4 at the canonical order - order explains ~23%, below the preregistered 50% threshold. So minibatch order is not the main driver of residual seed variance either. Both-val 8/8, epsilon .02 8/8 in this seed pair. Parallel replay-based verifier v3 PASS 6/6 max diff 0.**

Two W seeds x four order streams (order offset (k-1)*7919 on the minibatch RNG), JOINT_10K, width14. Limits: two replicates per condition, exploratory; broad H/R claims NOT_VERIFIED.
