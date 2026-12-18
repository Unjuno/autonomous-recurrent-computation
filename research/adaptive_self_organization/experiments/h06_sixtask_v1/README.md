# H06/R05/R12 six-task extension v1

Status: **COMPLETE - `H06_SIXTASK_V1_SUPPORTED` (`H06_PA14_ANY_SUPPORTED`) with the pass-count acquisition rule primary. Both 2:1 arms passed all six task gates on all six seeds (all-six 6/6 vs reference 0/6; combined .00024175 (W28) / .00015204 (W56) vs .22442), while the fixed-replay reference learned only the first and last tasks. Parallel replay-based verifier v2 PASS 6/6 max diff 0.**

Six tasks A->B->C->D->E->F at 2,000 updates each after Phase1; ratio 2:1 doubles the oldest task then round-robins others; widths 28/56; six seeds. Factor analysis (descriptive, n=18): TaskB and TaskD pass vs combined error -0.818.

Interpretation: the 2:1 replay schedule scales to six tasks with every gate passing on every seed; width56 best. Strongest cumulative-acquisition result in the series, still a synthetic six-task proxy; broad H/R claims NOT_VERIFIED.
