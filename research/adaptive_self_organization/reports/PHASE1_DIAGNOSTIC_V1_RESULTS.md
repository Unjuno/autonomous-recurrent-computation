# ARC-AOS Phase 1 diagnostic v1 — bounded negative-result diagnosis

Date: 2026-12-16 (Asia/Tokyo). Preregistration: [`../preregistration/PHASE1_DIAGNOSTIC_V1.md`](../preregistration/PHASE1_DIAGNOSTIC_V1.md); config [`../configs/phase1_diag_v1.json`](../configs/phase1_diag_v1.json); pre-run manifest [`../experiments/phase_01_diagnostic_v1/diagnostic_manifest.json`](../experiments/phase_01_diagnostic_v1/diagnostic_manifest.json).

## 1. Verdict and scope

**Diagnostic verdict: `FUNCTION_EVALUATION_DOMINATED`.**
**New task-learning attempts: 0.** The Phase 1 v1 exploratory gate remains **FAIL** (0/12 eligible cells, no selected cell); confirmation and Phase 2 remain **NOT_RUN**. The study learning ledger remains **180/2000** attempts. The diagnostic took 206.39 process CPU seconds (209.61 wall seconds) and modified no exploration record or checkpoint.

This is an explanatory, post-outcome diagnostic using only the frozen exploration archive (`~/ARC_Library/ARC_AOS_phase1_v1`, 180 records, 4,860 scheduled-checkpoint rows, 4,860 `.npz` checkpoints). Its preregistered decision rule had three conditions: at least 35 valid OLS fits, all 20 fixed microbenchmark rows finite, and median fitted A2/A0 per-update CPU ratio > 2.0 with ≥1 cell passing the optimistic equal-baseline-cost proxy where the actual count is 0. All held: 167/180 valid fits, 20/20 microbenchmark rows, median A2/A0 per-update ratio 5.146, and 7/12 proxy-eligible cells.

## 2. Q1 — Numerical stability

All 180 runs completed 6,000 updates (`status=ok`, 0 numerical failures, 0 infrastructure failures); all 4,860 scheduled-checkpoint history rows are finite, and all final validation/test arrays are finite. The 8 runs that lost the validation gate at a later check after first hitting it are retained; all regained a passing final checkpoint. Stable evidence from all checkpoints:

| Method | Runs | First hit | Final val pass | Final test pass | Lost gate after hit | Clip fraction med / max | Min slope | Max slope | Max slope-neg fraction | Max state abs | Max coef L2 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| A0 | 36 | 27 | 27 | 27 | 1 | 0.0626 / 0.205 | 0.005 | 1.500 | 0.0000 | 0.978 | 0 |
| A1 | 36 | 34 | 34 | 34 | 1 | 0.0612 / 0.459 | -2.941 | 2.498 | 0.1178 | 1.436 | 3.386 |
| A2 | 36 | 36 | 36 | 36 | 4 | 0.0464 / 0.147 | -2.398 | 2.573 | 0.0313 | 1.326 | 5.794 |
| A3 | 36 | 27 | 27 | 27 | 1 | 0.0532 / 0.168 | -0.201 | 1.657 | 0.0048 | 1.010 | 1.055 |
| A4 | 36 | 27 | 27 | 27 | 1 | 0.0555 / 0.216 | 0.006 | 1.500 | 0.0000 | 0.975 | 0 |

There is no evidence of numerical instability. A1/A2 learn limited negative-slope regions (A2 max slope-negative fraction 0.03125 across all best/worst checkpoints; final nonpolynomial median 0.0086) and bounded coefficients (A2 max row L2 3.960), consistent with unconstrained learned spline corrections; the protocol did not project them back to monotone shapes.

## 3. Q2 — Basis-domain occupancy

Corrections have compact support inside `[-3, 3]`. Across all scheduled checkpoints:

| Method | Min `|z|<3` fraction | Min `|z|<1.5` fraction | Max `|z|` | Max coefficient L2 |
|---|---:|---:|---:|---:|
| A0 | 0.99572 | 0.98112 | 4.547 | 0 |
| A1 | 1.00000 | 0.99302 | 2.614 | 3.386 |
| A2 | 0.99860 | 0.99098 | 5.047 | 5.794 |
| A3 | 0.99953 | 0.98940 | 3.352 | 1.055 |
| A4 | 0.99748 | 0.98553 | 4.494 | 0 |

A2's worst single-checkpoint occupancy is 99.86% inside `[-3,3]` and 99.10% inside `[-1.5,1.5]`; the final nonpolynomial inside-`[-1.5,1.5]` median is 0.9984 (A1 0.9994). Active basis fractions are concentrated in the five functions nearest typical preactivations: final A2 medians—polynomial `[0,.0024,.4981,1,1,.5011,.0017,0]`, nonpolynomial `[.0032,.0425,.5070,.9975,.9963,.4901,.0353,.0018]`, recurrent `[0,0,.4907,1,1,.5032,0,0]`, mixed `[.0009,.0084,.5024,.9996,.9991,.4948,.0037,.0004]`. Departures from compact support are rare and occur in baseline A0 too (max `|z|` 4.547); occupancy is not the explanation for the cost-gate failure.

## 4. Q3 — Cost decomposition

### 4.1 Existing-history OLS fits

For each run, CPU increments across the 26 post-update-0 scheduled intervals were fitted as `ΔCPU = a_r + b_r n`. Across 180 runs, median `R² = 0.910` (minimum 0.643), showing the two-component model captures most interval variation. Valid positive-intercept/positive-slope fits: 167/180 (A0 28/36, A4 31/36, A1 36/36, A2 36/36, A3 36/36); the 13 invalid fits are fast original-activation runs with slightly negative fitted intercepts caused by the 15.625 ms Windows `process_time` tick and short intervals, not bad training data. All slopes are usable and the preregistered minimum 35 valid fits was exceeded.

| Fit summary (A2 vs baseline) | vs A0 | vs A4 |
|---|---:|---:|
| Median per-update CPU ratio (`b_A2/b_base`) | 5.146 | 4.767 |
| Range of paired per-update ratio | 3.235–9.619 | 3.081–8.842 |
| Median per-checkpoint intercept ratio (`a_A2/a_base`) | 30.55 (unstable; see caveat) | 25.11 (unstable) |

Caveat: the per-checkpoint intercept ratio from history OLS is not reliable for the fast A0/A4 baselines because their fitted `a` is near zero/negative under clock quantization; median/range are distorted by near-zero denominators (negative ratios down to -665). The microbenchmark below directly measures scheduled-check components and is preferred for that component. The decision rule uses the stable per-update slope ratio and the proxy gate, not the noisy intercept ratio.

By width, median fitted A2/A0 per-update CPU ratios were **3.58×** (14), **5.15×** (28) and **7.45×** (56); ranges within width were 3.24–4.84, 4.09–5.72 and 5.46–9.62. This scaling with width is consistent with spline-basis evaluation and per-neuron contractions growing with `N` beyond the original-core step.

### 4.2 Fixed 20-checkpoint replay microbenchmark

Fixed subset: A0–A4 × widths 14/56 × families polynomial/nonpolynomial × seed 2026121801 × final checkpoint; one BLAS thread, FP64, process CPU, fixed warmups/repetitions (`step`: 1000 baseline / 100 adaptive reps; `basis`: 2000; 2560-row forward: 20; 32-row diagnostic forward: 200; checked `savez_compressed`: 10). Across 20 rows:

- **A2 training step vs A0:** median **7.15×** (range 4.29–11.36); history OLS gives 5.15× over actual training because it includes checkpoint/eval intervals and concurrent-worker effects.
- **Basis/spline share of adaptive step:** median **87.6%** for A2 (range 46.4–107.8%; values slightly above 100% reflect timing quantization/noise between separate timed calls); across all adaptive methods A1/A2/A3 median **91.3%**. Basis evaluation is the dominant adaptive step cost.
- **Scheduled-check components:** the 2560-row train+validation forward is the dominant check component and takes **127–546 ms** for A2 versus **3.9–27.3 ms** for A0/A4. Full check components (forward 2560 + cached diagnostic forward 32 + compressed serialization) are **17.65×** A0 median (range 16.98–21.01) for A2. Diagnostic 32-row and serialization times are small relative to full-split forward.
- Representative timings (ms): N14 polynomial A0 step 0.219 / A2 step 0.938 (4.29×), A0 eval2560 3.91 / A2 127.34 (32.5×); N56 polynomial A0 step 0.344 / A2 3.906 (11.36×), A0 eval2560 24.22 / A2 515.62 (21.3×). At N56, the isolated `basis(z)` probe for A0 is already ~4 ms — far larger than the original-core A0 training step 0.34 ms — showing the raw cost of evaluating the 9-spline anchored basis in pure NumPy on the diagnostic tensor.

## 5. Q4 — Were update savings overwhelmed by function evaluation?

Yes under the preregistered explanatory rule. The 36 paired A2-versus-A0 runs have median fitted per-update CPU ratio 5.146 (>2.0), and 7/12 cells satisfy the **full** exploratory eligibility filter when only paired costs are replaced by the optimistic equal-baseline-cost proxy `C_proxy(A2 hit) = cpu0_baseline + a_baseline*k(A2 hit) + b_baseline*u_A2` (actual eligible cells: 0/12). Proxy-passing cells (median proxy ratio vs A0 / A4; certified cheaper pairs vs each baseline):

| Cell | Proxy median ratio vs A0 | vs A4 | Certified cheaper pairs (A0 / A4) |
|---|---:|---:|---:|
| N14 polynomial | 0.564 | 0.562 | 3/3 / 3/3 |
| N14 nonpolynomial | 0.338 | 0.335 | 3/3 / 3/3 |
| N14 mixed | 0.459 | 0.634 | 3/3 / 3/3 |
| N28 polynomial | 0.513 | 0.514 | 3/3 / 3/3 |
| N28 nonpolynomial | 0.298 | 0.298 | 3/3 / 3/3 |
| N28 mixed | 0.499 | 0.506 | 3/3 / 3/3 |
| N56 nonpolynomial | 0.268 | 0.264 | 3/3 / 3/3 |

Note: there are 36 A2 runs × 2 baselines = 72 pair rows (`proxy_pairs.csv`), 36 pairs per comparator. The decision's median per-update ratio is A2/A0 over the 36 paired A2/A0 runs, as frozen. The optimistic proxy is a **hypothetical counterfactual** that assigns baseline per-update/per-check cost to A2's observed update count; it is not measured A2 performance, not a rescue, and cannot change the v1 verdict. It demonstrates that the observed update-count reductions would have been sufficient in 7 cells if adaptive overhead matched baseline cost, so the realized cost failure is explained by evaluation overhead (spline basis evaluation in both training and scheduled full-split validation), not by lack of learning benefit.

The 5 cells that do not pass even under proxy are the recurrent cells N14/N28/N56 (baseline median update lower bounds 100–500 <2000, and A2's proxy ratios are 0.568–1.773 with too few certified cheaper pairs against A0) plus N56 polynomial and N56 mixed (baseline median update lower bound 1750 <2000; N56 mixed also has proxy medians 0.86 >0.70 and only 2/3 certified pairs). This is consistent with the `UPDATE_LIMITED` interpretation on easier cells even though the overall hard-task cost failure is function-evaluation dominated.

## 6. Verification and provenance

- [`diagnostic_manifest.json`](../experiments/phase_01_diagnostic_v1/diagnostic_manifest.json) freezes the preregistration, config, diagnostic/verifier scripts, model, original core and Phase 1 summary files before execution (text hashes canonical LF; dataset/archive-manifest raw SHA256). `diagnostic_manifest_attempt1.json` and `attempt1_error.txt` preserve the first launch's failure (Windows `time.process_time` quantization produced 0.0 for short 3-repetition forward timing; fixed by larger frozen repetition counts and a positive-timing guard before any valid diagnostic output existed; no outcome or threshold changed).
- Diagnostic v1 verifier **FAIL is preserved** in [`verification_v1_fail.json`](../experiments/phase_01_diagnostic_v1/verification_v1_fail.json) / [`verification_v1_fail.csv`](../experiments/phase_01_diagnostic_v1/verification_v1_fail.csv). Its two failures were verifier-only: Windows backslash checkpoint paths were compared to POSIX manifest paths, and it expected 36 proxy rows instead of the actual 72 (36 pairs per comparator). No diagnostic output was altered.
- Independent verifier v2 ([`../../src/phase1_diagnostic_verify_v2.py`](../../src/phase1_diagnostic_verify_v2.py)) **PASS 11/11** in [`verification.json`](../experiments/phase_01_diagnostic_v1/verification.json) / [`verification.csv`](../experiments/phase_01_diagnostic_v1/verification.csv). It verifies the frozen manifest hashes, all 5,042 archive files against the published SHA256 archive manifest (no altered files), no new records/checkpoints (still 180/4,860), all 180 records `ok` at 6,000 updates, original Phase 1 selection still `FAIL`/none, independent recomputation of all 180 OLS fits, fixed 20-row microbenchmark design and arithmetic/checkpoint hashes, independent recomputation of all 72 proxy pairs and cells, and the frozen diagnostic decision rule (`FUNCTION_EVALUATION_DOMINATED`).
- Diagnostic outputs: [`diagnostic.json`](../experiments/phase_01_diagnostic_v1/diagnostic.json), [`history_fits.csv`](../experiments/phase_01_diagnostic_v1/history_fits.csv), [`microbench.csv`](../experiments/phase_01_diagnostic_v1/microbench.csv), [`proxy_pairs.csv`](../experiments/phase_01_diagnostic_v1/proxy_pairs.csv), [`proxy_cells.json`](../experiments/phase_01_diagnostic_v1/proxy_cells.json). Full archive remains external; its checksums are in Phase 1 `archive_manifest.csv`.

## 7. Conclusion and next question

The exploratory cost failure is real for the tested pure-NumPy implementation and is specifically a **function-evaluation overhead** problem: compact spline basis construction/evaluation and coefficient contractions make adaptive training/evaluation steps 4–11× (training) and ~17× (full scheduled checks) more expensive than the original-core path. Learned activation adaptation nevertheless improves optimization/quality on hard tasks (A2 36/36 quality vs 27/36 for baselines; A1 34/36), so a new implementation-level study could be scientifically justified to ask whether a cheaper spline kernel — e.g., fewer allocated basis elements, vectorized local-support evaluation, or a compiled kernel with a separately preregistered backend — can bring the per-step/check overhead low enough to realize the observed update savings. Any such work **must be a new preregistered version with its own frozen plan/config/run counter**; it cannot rescue v1 or authorize Phase 2, and any positive result would remain implementation-specific and separate from circuit-sharing claims.

**Next research question:** Can the mathematically identical anchored compact-spline adaptive activation be evaluated with a kernel whose measured CPU overhead is low enough that the same fixed thresholds yield lower realized CPU cost on the hard nonpolynomial tasks, while preserving all Phase 1 quality/safety gates? Until that is separately preregistered and verified, Phase 1 v1 remains FAIL and no Phase 2 claim is allowed.
