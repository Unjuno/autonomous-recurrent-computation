# H06/R05/R12 joint-budget replay v1 (three tasks, width 28)

Status: **COMPLETE - `H06_JOINT_BUDGET_REPLAY_V1_NOT_SUPPORTED` (`H06_JOINT_ADDS_NOT_SUPPORTED`). Weighting the current task 0.5 and the 2:1 old pool 0.5 (JOINT_PLUS_RATIO, combined 0.000942447, all-3 6/6) did not beat plain 2:1 replay (0.000855733, all-3 6/6). Balanced joint training was 0.000875602 (all-3 6/6) and fixed replay 0.267998 (all-3 0/6). Replay-based verifier v2 PASS 6/6 max diff 5.55e-17.**

Three tasks A->B->C at 2,000 updates each, width28, 4 arms x 6 seeds. JOINT_PLUS_RATIO = 0.5*current + 0.5*mean(old draws [A,A,B] in P3 / [A,A] in P2).
