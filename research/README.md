# Reward provision research — 2026-12-14

The autonomous recurrence, bounded activation and fixed IO remain unchanged. The research objective is to optimize the training rewards, not to specify hidden computation.

- [Finite-horizon exact and directional reward control](reward_control/README.md)
- [Conflict-aware reward weights and shared-tangent time selection](reward_conflict/README.md)
- [Micro summaries](reward_conflict/micro_summary.csv)
- [Dense scaling pilot](reward_conflict/dense_summary.csv)

These are exploratory studies. Negative results and incomplete comparisons are retained. Aggregate results and selected standalone algorithms are published here; the complete run scripts, logs, datasets and checkpoints are in the separate research bundles. The artifact checksum for the new bundle is:

`0ee6343e7516dda464e3a4e42498e3753c9dbe256d9a511d6358a66be5cc0e77  ARC_REWARD_CONFLICT_20261214.zip`

The previous bundle is named `ARC_REWARD_CONTROL_20261214.zip`. Neither bundle is claimed to be downloadable from this repository.

## Reward calibration and finite-time flow

[Latest independent micro comparisons and matrix-free diagnostic](reward_calibration/README.md): 880 training runs, 320-state candidate audit, finite-time surrogate and Krylov checks. The optimizer has not yet established a dense scaling advantage.

## Adaptive residual-flow candidate selection

[Error bounds, priority refinement and independent learning pilot](reward_adaptive/README.md): 48 diagnostic states, 36 new dense runs; reduced kernel-product count but no established wall-time or scaling advantage. Architecture unchanged.

## Event-triggered reward selection

[Commitment and selection-frequency pilot](reward_trigger/README.md): 48 completed runs, 47.20% fewer kernel products than periodic flow across completed widths, but sparse flow wins at width56 and known-time fixed remains strong. Width128 incomplete. Architecture unchanged.

## Reward commitment and first-step feasibility

[Commitment and feasibility pilots](reward_commitment/README.md): 96 runs, including completed width128 comparisons; adaptive duration fails its operational gates, inexpensive reassignment beats fixed-time on 3/3 initial width128 seeds and 2/3 fresh seeds. A necessary-condition screen helps width56 but not128. Architecture unchanged; no universal or scalable superiority established.
