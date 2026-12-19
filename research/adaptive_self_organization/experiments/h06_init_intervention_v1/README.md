# H06/R05/R12 init-intervention v1

Status: **COMPLETE - `H06_ALIGNMENT_NOT_CAUSAL_EXPLORATORY`. Rotating the orthogonal W0 toward (+0.5) or away from (-0.5) the top-4 TaskA+TaskB gradient subspace, or toward a random 4-dim subspace (control), and re-orthonormalizing: median combined error ALIGN_PLUS 0.00275491 > BASE 0.0025508 > RANDOM_PLUS 0.00231867. So aligning the init with the task-gradient subspace does not improve outcomes (it is slightly worse than a random rotation), i.e. the W0-gradient alignment is not causal. Eta^2 seed 0.448, variant 0.181, residual 0.371. Both-val 11/12, epsilon .02 12/12. Parallel replay-based verifier PASS 6/6 max diff 0.**

Single alpha, 3 seeds, single replicate per cell. Toy proxy only; broad H/R targets NOT_VERIFIED.
