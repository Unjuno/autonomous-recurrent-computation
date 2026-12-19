# H06/R05/R12 joint-budget replay v1 - result report

Date: 2026-12-19. Prereg: `../preregistration/H06_JOINT_BUDGET_REPLAY_V1.md`; experiment: `../experiments/h06_joint_budget_replay_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H06_JOINT_BUDGET_REPLAY_V1_NOT_SUPPORTED` (`H06_JOINT_ADDS_NOT_SUPPORTED`). Medians: RATIO_2_1 0.000855733 (A 6/6, B 6/6, all-3 6/6); JOINT_PLUS_RATIO 0.000942447 (A 6/6, B 6/6, all-3 6/6); JOINT_BALANCED 0.000875602 (all-3 6/6); REPLAY_FIXED 0.267998 (all-3 0/6). Replay-based verifier v2 PASS 6/6 max diff 5.55e-17.

- Interpretation: the half/half joint weighting over the 2:1 pool does not add to plain 2:1 replay (it is slightly worse); balanced joint training alone is comparable to it, and all replay variants are far better than fixed replay. So on this protocol the 2:1 schedule is the useful ingredient and the balanced-joint reweighting does not improve it. Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.
