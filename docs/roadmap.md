# Roadmap

## Fixed baseline

Maintain one-shot input, one shared matrix, synchronous updates, bounded piecewise-quadratic activation and fixed IO. Revisit the architecture only when a concrete structural limitation is demonstrated and cannot be addressed under the research constraints.

## R1 — Automated reward provision

- First study 1–10 independent weights and fixed sparse topologies with known exact targets. Diagnose sign traps, incompatible time assignments and optimization interference separately.
- Compare simple fixed-time, free assignment, annealing, reassignment, and bounded look-ahead policies. Match **total attempted updates and probe cost**, not just accepted updates.
- Optimize teacher/time selection and multi-block reward schedules; keep known acquired functions in the evaluation objective without prescribing internal circuits.
- Evaluate on unseen seeds and independently generated data splits. Report per-teacher NMSE, success fraction and uncertainty, including failures.
- Pre-register comparisons before examining confirmation seeds. Initial illustrative success threshold: every teacher NMSE <= 0.001. This is a task-specific threshold, not a universal criterion.

## R2 — Scaling

Independently vary width, number of active input coordinates, teacher count, horizon, and total training compute. Use fixed task families where possible and document any change in difficulty or target distribution. Include the embedding-of-smaller-solutions control to separate representability from training. Compare fixed time and simple reassignment under identical precision, initialization, optimizer and compute. For dense matrices, count total attempted multiply-accumulates as well as actual runtime and memory.

Evaluate initial input information scaling explicitly: existing large-width arithmetic studies still use two raw input variables. NLP, long-input processing, arbitrary-time inference and language generation remain untested.

## R3 — Causal evidence

Distinguish multi-output correctness from actual circuit reuse. Analyze trajectories, gradients, stability and carefully controlled interventions as diagnostics, without adding a reward that forces a preconceived internal organization.

## Acceptance criteria

A successful reward policy should improve held-out task performance or reliably acquired function count at equal compute, not merely achieve a lower target-assisted minimum. A positive scaling conclusion requires a reproducible increase in usable capacity across independent trials, and explicit confidence/uncertainty. No scaling advantage over conventional networks has been established.
