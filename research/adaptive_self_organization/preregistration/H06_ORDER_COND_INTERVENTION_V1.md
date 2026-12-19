# H06/R05/R12 order-conditional per-direction init intervention v1

Status: fixed before training. Date: 2026-12-19. 12 new learning attempts (6 arms x 2 W seeds); prior ledger 3,287 -> 3,299. User-authorized no-fixed-cap phase.

## Scope

The replicated factorials showed the init effect is order-conditional (eta^2 init .4475, interaction .4923, pure .0565); a W0 rotation toward the full-train task-gradient subspace was not causal. This v1 recomputes the subspace under each order stream's own first minibatches and rotates W0 along it, with a random-direction control, testing whether the alignment intervention is causal when order-consistent.

## Frozen model and protocol

- Fresh data seed 2026134400; W seeds 2026134401..4402.
- JOINT_10K on the plain torch core width14/horizon6 (196-param W), 10,000 updates, gate every 250 (strict .01, epsilon .02), fingerprints every 100.
- Order stream k in {1,2}: minibatch RNG offset (k-1)*7919 applied to training and to the intervention's gradient computation.
- Intervention at init (arms ending _ALIGN or _RAND): gA,gB from the FIRST minibatch of each task drawn from the order's gradient RNG; U = top-4 left singular vectors of gA+gB (for _RAND, QR of rng(seed+777+(k-1)*13) normal); W0 <- orthonormalize(W0 + 0.5 U (U^T W0)).
- Arms (6x2=12): ORD1_BASE, ORD1_ALIGN, ORD1_RAND, ORD2_BASE, ORD2_ALIGN, ORD2_RAND.

## Frozen criteria and verdicts

- For each order k: `causal_k` iff median combined(ORDk_ALIGN) < median combined(ORDk_BASE) AND < median combined(ORDk_RAND).
- `H06_ORDER_COND_ALIGNMENT_CAUSAL_EXPLORATORY` iff causal_1 AND causal_2; else `H06_ORDER_COND_ALIGNMENT_NOT_CAUSAL_EXPLORATORY` (overall verdict).
- Per-arm medians and pass counts reported. No threshold changes after outcomes.

## Limits

Synthetic two-task quadratic proxy, width14, 6 arms x 2 W seeds, single replicate per cell, 10K updates, 9 parallel CPU workers; single alpha; noisy medians; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06oi_freeze.py`, `src/h06oi_runner.py`, `src/h06oi_archive_manifest.py`, `src/h06oi_verify.py`, config `configs/h06_order_cond_intervention_v1.json`, `experiments/h06_order_cond_intervention_v1/`, `reports/H06_ORDER_COND_INTERVENTION_V1.md`.
