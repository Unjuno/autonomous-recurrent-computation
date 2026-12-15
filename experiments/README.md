# Experimental record (2026-12-14)

These are exploratory historical studies, not new results obtained when organizing this repository. NMSE is mean squared error normalized by training-target variance. "All-hit" means every requested target has absolute error <= 0.025 for a test input. In the micro studies "success" means every teacher has held-out NMSE <= 0.001. Oracle and calibrated extraction are not interchangeable. See the [archive inventory](../reproducibility/archive-inventory.md) for provenance and original artifacts.

| Study | Runs / settings | Main finding |
|---|---|---|
| Initial handoff | Early multi-time and composite tasks, analytic 14-state / 38-edge construction | Exact arithmetic is constructively possible; training and functional reuse remain separate |
| Time rewards | 55 runs, 14 states, 8 steps, 3 teachers | Fully free timing was poor; batch-common mixed selection improved extraction |
| Annealing | 150 runs, 14 states, 8 steps | Early/middle shrinkage improved free timing but did not consistently beat fixed timing |
| Unordered point reward | 30 runs, 3 arithmetic teachers | 98.95% all-hit with adaptive-position annealing versus 99.88% fixed |
| Point reward scaling | 60 runs, width 14–128, 3–8 teachers | Increasing time or width alone did not reliably increase learned capacity |
| Minimal responses | 96 runs, width 14, 1–3 teachers | Time assignment and the arithmetic target both matter |
| Sparse micro reward | 1,200 runs, 1–10 edges | Random exploration fixed the one-edge dead gradient; most larger cases remained difficult |
| Reward optimizer v1 | 490 new runs | Longer joint look-ahead helped some tasks; total success and compute efficiency lagged fixed timing |
| Reward optimizer v2/v3 scaling | 105 runs, width 14–256, 8 or 16 teachers | Positive results at some widths/seeds did not persist consistently; fixed timing remained competitive |

The original studies have different targets, splits, precision and budgets. Do not pool them into a single statistical result.

## Micro reward: 1–10 edges

Each row of the underlying experiment has 20 seeds per policy; 2,000 updates, Adam, FP64, batch 32, 6 internal steps. Success totals across ten **different** tasks (200 runs per policy): fixed 83, free 27, stochastic point 20, stochastic adaptive 36, annealed exploration 36, batch-common annealing 48. Task complexity and topology are confounded with edge count. This is not a controlled causal parameter scaling law.

## Optimizer v1, 8,000-update extension

Five seeds per task/policy. Median worst-teacher NMSE (lower is better):

| Edges | Fixed | Joint look-ahead 256 |
|---:|---:|---:|
| 5 | .001302 | .002932 |
| 6 | 1.097401 | .170437 |
| 7 | .116851 | .025719 |
| 8 | .672631 | .000508 |
| 9 | .000043 | .000679 |
| 10 | .003434 | .021496 |

Success totals: fixed 11/30; joint-256 8/30. Fixed and optimizer have equal accepted update counts but unequal total cost. The eight-edge success case is evidence of an alternate response schedule, not a proof of optimizer-wide superiority.

## Latest compute-matched dense scaling

The [compact CSV](scaling_v2_v3.csv) reports the initial three seeds and new-seed confirmation cohort separately at matched matrix-operation proxy budgets. Width 14/28/56/128/256; FP32, 16 internal steps for 8 teachers, 32 for 16 teachers; batch 32, probe 128, Adam lr=0.001. Hardware recorded: AMD EPYC 9V74, NumPy 2.3.5, Numba 0.65.1, OpenBLAS 0.3.30, BLAS one thread, clock unmeasured. v2 and v3 accept 1,024 updates and attempt 3,072; the comparison budget is approximately 3,157 equivalent updates including probe matrix operations. This proxy does not match exact wall-clock time or hardware utilization.

On new seeds with 8 teachers, all-hit medians for fixed/reassignment/v2/v3 are 98.61/98.95/81.03/96.12% at width 56 and 94.87/96.29/73.80/78.88% at width 128. At width 256 they are 78.15/43.58/11.62/52.22%. With 16 teachers at width 128, fixed/reassignment/v2 give 63.43/28.78/8.76%. Teacher count and horizon both change in the latter comparison.

**Conclusion:** the empirical benefit of the reward optimizer does not yet scale robustly. This does not disprove the constructive expressivity results. No broad generalization, causal reuse or NLP claims follow.

## Reproduction

The clean reference can be tested independently (see root README). The historical run artifacts include original scripts, per-run logs, datasets, checkpoints and verification outputs; see the artifact inventory. The compact CSV is a rounded selected-column export, not a substitute for the original full dataset. No historical training sweep was re-run for this repository organization.

## Subsequent research (2026-12-14–15)

This page preserves the initial historical record. The updated [research index](../research/README.md) covers all subsequent reward-control, ordered language, fitting, hold/switch, amortization, length-cost, width, expressivity, and analytic-difficulty studies. NLP is no longer untested, but the pilots did not demonstrate language-model equivalence. The later studies use different metrics and budgets; the historical definitions above must not be applied indiscriminately.
