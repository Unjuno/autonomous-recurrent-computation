# H06/R05/R12 order x init factorial v1

Status: fixed before training. Date 2026-12-19. 12 new learning attempts (3 W seeds x 4 order streams); prior ledger 3,179 -> 3,191. User-authorized no-fixed-cap phase.

## Scope

The single-factor order replication explained only ~23% of the seed spread. This v1 runs a small two-way design (3 initial-W seeds x 4 minibatch-order streams = 12 runs) and reports a variance decomposition (eta^2) of final combined test error into init, order and residual components.

## Frozen model and protocol

- Fresh data seed 2026133700; W seeds 2026133701..3703; order arms ORD_1..ORD_4 with minibatch RNG offset (k-1)*7919.
- JOINT_10K: balanced joint 0.5 A+0.5 B every update on the plain torch core width14/horizon6 (196-param W), 10,000 updates, both-task validation gate every 250 (strict .01, epsilon .02 recorded), fingerprints every 100 updates.
- Arms (4x3=12): ORD_1..ORD_4; model seeds are the three W seeds.

## Frozen criteria and verdicts

- Two-way decomposition of final combined error x_{ij} (i=W seed, j=order):
  grand mean, row means m_i, column means n_j;
  SS_init = 4*sum_i (m_i-grand)^2, SS_order = 3*sum_j (n_j-grand)^2,
  SS_tot = sum_ij (x_ij-grand)^2, SS_res = SS_tot - SS_init - SS_order;
  eta2_init = SS_init/SS_tot, eta2_order = SS_order/SS_tot, eta2_res = SS_res/SS_tot.
- `H06_ORDER_DRIVEN_EXPLORATORY` iff eta2_order >= .5; `H06_INIT_DRIVEN_EXPLORATORY` iff eta2_init >= .5 (and > eta2_order); else `H06_VARIANCE_UNEXPLAINED_EXPLORATORY` (overall verdict).
- Strict/epsilon pass counts and per-cell values reported. No threshold changes after outcomes.

## Limits

Synthetic two-task quadratic proxy, width14, 3 W seeds x 4 orders, single replicate per cell, 10K updates, 9 parallel CPU workers; single-replicate cells give a noisy eta^2 (residual confounded with interaction); exploratory only; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06of_freeze.py`, `src/h06of_runner.py`, `src/h06of_archive_manifest.py`, `src/h06of_verify.py`, config `configs/h06_order_init_factorial_v1.json`, `experiments/h06_order_init_factorial_v1/`, `reports/H06_ORDER_INIT_FACTORIAL_V1.md`.
