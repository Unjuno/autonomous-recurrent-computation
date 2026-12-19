# H06/R05/R12 replay + movement-cost combination v1 (three tasks, width 28)

Status: **COMPLETE - `H06_REPLAY_MOVECOST_V1_NOT_SUPPORTED` (`H06_MOVEMENT_ADDS_NOT_SUPPORTED`). Adding the L1 movement-cost penalty (mu .5) to the supported 2:1 replay schedule makes the combined median error worse: RATIO_2_1_MOVE 0.0026357 vs RATIO_2_1 0.000717546 (3.7x worse), while movement mass falls to 0.0150. Movement only: combined 0.586806 with movement 0.0054; fixed replay 0.161043. So movement cost does not add to replay on this protocol. Parallel replay-based verifier v2 PASS 6/6 max diff 8.7e-19.**

Three quadratic tasks A->B->C at 2,000 updates each, width28, ratio 2:1 draws A x2 (Phase2) and A x2,B x1 (Phase3), movement penalty mu*sign(W-W_pre)/width^2 from Phase2 with W_pre fixed after Phase1. 4 arms x 3 seeds.
