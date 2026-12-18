# H06/R05/R12 four-task extension v2 (corrected config) - preregistration

Status: fixed before training. Date 2026-12-19. 18 new learning attempts (3 arms x 6 seeds); prior ledger 3,107 -> 3,125. Same design as v1 (four tasks A->B->C->D, 2,000 updates each, REPLAY_FIXED_W28 reference vs RATIO_2_1_W28 and RATIO_2_1_W56, per-seed TaskB/TaskD gate tables), but v1's frozen config listed only three tasks (taskD data missing); v1 ran zero learning attempts so the ledger is unchanged. This v2 uses the corrected config with `tasks` A-D and a fresh data seed 2026133200.

Frozen criteria (identical to v1): for each ratio arm vs REPLAY_FIXED_W28 - old tasks retained (A,B,C pass counts >= reference and medians < reference), acquisition preserved (TaskD pass count >= reference and median <= reference), primary improved (all-four pass count >= reference and combined median < reference); arm supported iff all three; overall supported iff any arm supported.

Limits: synthetic four-task quadratic proxy, width28/56, six seeds, replay-based verifier; no broad H06/R05/R12/H16/final-target claim.
