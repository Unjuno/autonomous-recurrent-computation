# Phase 1 v1 bounded negative-result diagnostic — preregistration

Date fixed: 2026-12-16 (Asia/Tokyo). Authority: negative-result continuation in
`preregistration/PHASE1_V1.md` and `reports/DESIGN_AUDIT.md` §9. Exact parameters:
`configs/phase1_diag_v1.json`. This diagnostic is **post-outcome explanatory work**
after the Phase 1 v1 exploratory gate failed. It cannot change that FAIL, select a
cell, authorize confirmation or authorize Phase 2. It is a separately counted
diagnostic with **zero new task-learning attempts**; the study learning ledger
remains 180/2000. Its benchmark/replay compute is reported separately.

## Question

Why did the adaptive method A2 fail the preregistered cost gate despite reaching
the validation gate in all 36 exploratory runs? Specifically: (Q1) was there any
numerical instability, (Q2) did states leave the compact spline domain or drive
unbounded coefficients, (Q3) how much CPU belongs to per-update optimization
versus scheduled evaluation/diagnostics/serialization, and what is the measured
basis/spline share of the adaptive training step, and (Q4) is the observed
update-count saving overwhelmed by the adaptive per-step/function-evaluation
overhead? The diagnostic is explanatory; it does not test a new rescue method.

## Design, methods, cells, seeds, cap and attempts

- **Data/seeds:** reuse only the frozen exploration archive
  `~/ARC_Library/ARC_AOS_phase1_v1` (data seed 2026121800, model seeds
  2026121801–2026121803). No new data draw, model seed or training attempt.
- **Q1/Q2:** analyze all 180 existing run records and all 4,860 scheduled-check
  diagnostic rows (5 methods × 3 widths × 4 families × 3 seeds). For stability:
  final status, finite flags, lost-gate-after-hit count, clip fractions, slope
  range and negative-slope fractions. For basis occupancy: fractions of fixed
  probe preactivations inside `[-3,3]` and `[-1.5,1.5]`, active-basis fractions,
  coefficient L2 and state amplitude, by method/family, including worst-case
  checkpoint and final-checkpoint medians.
- **Q3a history cost decomposition:** for each of the 180 runs fit, by ordinary
  least squares with intercept, the 26 consecutive interval CPU differences
  (after update 0 through update 6,000) against interval update count `n`:
  `ΔCPU = a_r + b_r n`. `b_r` estimates per-update CPU; `a_r` estimates the
  per-scheduled-check CPU (full train/validation evaluation, 32-row diagnostic,
  checkpoint serialization); `cpu0` is the recorded CPU at update 0 (loading,
  initialization and check 0). Report fitted intercept/slope, `R²`, and the
  reconstructed cumulative trajectory. This uses only saved `histories.csv`
  values, no re-timing of training.
- **Q3b replay microbenchmark:** fixed subset = methods A0–A4 × widths 14 and 56
  × families polynomial and nonpolynomial × seed 2026121801 × final checkpoint
  (20 checkpoints). One BLAS thread, FP64 NumPy, process CPU timing, fixed
  warm-up, fixed repetition counts in the config. On each checkpoint:
  1. training step: `original_loss_grad` for A0/A4, `loss_grad` for A1/A2
     (`compute_grad_c=True`) and A3 (`compute_grad_c=False`) at batch 32 using
     the first 32 training rows;
  2. `basis(z)` alone evaluated 200 times on the fixed actual preactivation
     tensor from a batch-32 cache (shape 6×32×N); for A0/A4 this is a diagnostic
     comparison only and is not part of their timed original-core training;
  3. scheduled-check forward cost on full 2,048-row train and 512-row validation
     via unchanged `original_rollout` for A0/A4 and `forward` for A1/A2/A3,
     plus a 32-row cached diagnostic forward and compressed checkpoint
     serialization to a temporary path outside the archive.
  Report raw timings, ratios to paired A0, and basis share of adaptive step.
- **Q4 optimistic counterfactual proxy:** for each of the 36 A2-versus-baseline
  pairs and 12 cells, substitute each baseline's fitted cost coefficients
  (`cpu0_b`, `a_b`, `b_b`) into A2's observed first-hit update and scheduled-check
  count: `C_proxy(A2 hit)=cpu0_b + a_b*k(A2 hit) + b_b*u_A2`, where `k` is the
  number of positive scheduled checks through `u`. Baseline denominator is the
  same fitted baseline trajectory at its observed first hit if observed, or at
  update 6,000 if administratively censored. Apply the frozen paired-ratio
  certification and selection cost conditions (2/3 certified cheaper, median
  ratio <=0.70 against both A0 and A4, plus the actual A2 success/final-val and
  baseline median-update filters) to these proxy costs. This is a hypothetical
  equal-baseline-cost calculation, not an alternative measurement of Phase 1
  and not evidence of actual performance.
- **Update cap:** 6,000 already completed in exploration; no additional updates.
- **Maximum new learning attempts:** 0. Maximum diagnostic checkpoints/records
  read: all existing; maximum new checkpoints trained: 0.

## Frozen decision rule (descriptive, never replaces Phase 1 gate)

First require valid evidence: at least 35/36 usable OLS fits with finite positive
slopes/intercepts and all 20 microbenchmark rows finite; otherwise outcome is
`INCONCLUSIVE`.

Primary explanatory outcome on the observed data:

- `FUNCTION_EVALUATION_DOMINATED` if the median across 36 paired runs of fitted
  per-update CPU ratio `b_A2 / b_A0` is **> 2.0**, AND at least one of the 12
  cells satisfies the full exploratory eligibility conjunction when only the
  paired cost measurements are replaced by the optimistic proxy above (while
  the actual number of eligible cells is 0).
- `MIXED_OVERHEAD` if the median per-update ratio is > 2.0 but zero cells pass
  under the optimistic proxy.
- `UPDATE_LIMITED` if the median per-update ratio is <= 2.0.

Report fitted per-check cost ratio `a_A2/a_A0`, basis share, component timings,
Q1/Q2 descriptions and proxy cell passes alongside the outcome. No original
threshold, run record, verdict or checkpoint is modified. All diagnostic code,
config, plan and input hashes are frozen in
`experiments/phase_01_diagnostic_v1/diagnostic_manifest.json` before running the
diagnostic script.
