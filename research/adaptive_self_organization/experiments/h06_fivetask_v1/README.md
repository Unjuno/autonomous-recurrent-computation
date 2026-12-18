# H06/R05/R12 five-task extension v1

Status: **COMPLETE - `H06_FIVETASK_V1_SUPPORTED` (`H06_PA13_ANY_SUPPORTED`) under the preregistered pass-count acquisition rule and all-five-gates primary criterion. Both 2:1 ratio arms passed all five task gates on all six seeds (A-E 6/6; all-five 6/6 vs reference 0/6; combined RATIO_2_1_W28 .00039655, RATIO_2_1_W56 .00015987 vs reference .36375), while the fixed-replay reference learned only A and E. Descriptive factor analysis: TaskB pass and TaskD pass each correlate strongly negatively with final combined error (Spearman -.818 across 18 runs). Replay-based verifier v3 PASS 6/6 max diff 0.**

Naming erratum: run IDs and per-arm verdict labels carry the inherited H06G12_/H06G11_ prefixes (documented in label_erratum.txt). Five tasks A->B->C->D->E at 2,000 updates each (10 blocks x200) after Phase1; ratio 2:1 doubles the oldest task then round-robins others. Widths 28/56. Six seeds.

Interpretation: the 2:1 replay schedule scales to five tasks with every gate passing on every seed, and width56 is best. This is the strongest cumulative-acquisition result in the series and, with the pass-count criterion, the first formally supported five-task outcome. It remains a synthetic five-task proxy; broad H/R claims are NOT_VERIFIED.
