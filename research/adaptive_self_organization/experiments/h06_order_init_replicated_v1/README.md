# H06/R05/R12 replicated factorial v1 (order x init)

Status: **COMPLETE - `H06_MIXED_EXPLORATORY`. A 2 W-init seeds x 3 order streams x 2 replicates design (12 runs) decomposes the variance of final combined error as eta^2 init = 0.462, order = 0.016, init x order interaction = 0.484, pure replicate noise = 0.037. With replicates, the residual that the single-replicate study left at .758 splits almost entirely into the init x order interaction (.484) plus a small pure noise term (.037); initialization (.462) and interaction are nearly equal and order alone is negligible. So cells are strongly seed-specific in a way that depends on the order stream - i.e. the 'init effect' is itself order-conditional. Parallel replay-based verifier v2 PASS 6/6 max diff 0.**

2 W seeds (2026134001-4002), 3 order streams (offsets 0/7919/15838), 2 replicates (offset 104729), JOINT_10K width14.
