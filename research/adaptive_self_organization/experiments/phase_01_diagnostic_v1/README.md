# ARC-AOS Phase 1 v1 bounded negative-result diagnostic

Status: **COMPLETE — diagnostic verdict `FUNCTION_EVALUATION_DOMINATED`; zero new
task-learning attempts.** The Phase 1 v1 exploratory gate remains **FAIL**
(0/12 eligible cells, no selected cell), confirmation and Phase 2 remain
**NOT_RUN**, and the study learning ledger remains **180/2000**. Full report:
[`../../reports/PHASE1_DIAGNOSTIC_V1_RESULTS.md`](../../reports/PHASE1_DIAGNOSTIC_V1_RESULTS.md).
Preregistration: [`../../preregistration/PHASE1_DIAGNOSTIC_V1.md`](../../preregistration/PHASE1_DIAGNOSTIC_V1.md);
config: [`../../configs/phase1_diag_v1.json`](../../configs/phase1_diag_v1.json).

This is post-outcome explanatory work using only the frozen exploration archive
`~/ARC_Library/ARC_AOS_phase1_v1` (180 records, 4,860 scheduled checkpoints/rows;
hashes in [`../phase_01_exploration/archive_manifest.csv`](../phase_01_exploration/archive_manifest.csv)).
No exploration record, checkpoint, verdict, threshold or selection rule was
modified; no model was trained.

## Key findings

- **Stability/occupancy (Q1/Q2):** all 180 runs `ok` at 6,000 updates, all 4,860
  checkpoint rows and final arrays finite; 0 nonfinite rows. A2 min inside
  `[-3,3]` fraction 0.99860 (inside `[-1.5,1.5]` 0.99098), max coefficient L2
  5.794, max row L2 3.960, max slope-negative fraction 0.03125. No divergence
  and no loss of compact basis support explain the gate failure.
- **History OLS decomposition (Q3a):** fitting each run's 26 post-update-0 CPU
  increments as `ΔCPU = a + b·n_updates` gives 167/180 valid positive fits,
  median `R²` 0.910 (min 0.643); reconstruction error median 3.6e-15. Median
  fitted per-update CPU ratio A2/A0 = **5.146** (A2/A4 = **4.767**), increasing
  with width (3.58x at N14, 5.15x at N28, 7.45x at N56). Fast A0/A4 intercepts
  are noise-dominated under the 15.625 ms Windows CPU clock tick, so the paired
  intercept ratio (median 30.55) is reported with that caveat.
- **Replay microbenchmark (Q3b):** fixed 20 checkpoints (methods A0–A4 x widths
  14/56 x polynomial/nonpolynomial x seed 2026121801 x final; one BLAS thread,
  FP64, process CPU, fixed reps in config). A2 training step median **7.15x**
  A0 (range 4.29–11.36x); orthonormal compact-spline basis evaluation is median
  **87.6%** of the adaptive step (range 46.4–107.8% including timing noise).
  Full scheduled-check components (2560-row forward + 32-row diagnostic +
  compressed checkpoint serialization) median **17.65x** A0 (range 16.98–21.01x).
- **Optimistic counterfactual proxy (Q4):** assigning each baseline's fitted
  cost curve to A2's actual hit update and check count gives 7/12 cells passing
  the full exploratory eligibility filter (actual 0/12): all N14/N28 cells except
  recurrent, plus N56 nonpolynomial. This is a hypothetical equal-baseline-cost
  substitution, not measured A2 performance and not a rescue. The 5 remaining
  cells are update-limited (recurrent cells and N56 polynomial/mixed with
  baseline median lower bound <2000).

## Provenance and verification

- [`diagnostic_manifest.json`](diagnostic_manifest.json): final pre-run freeze of
  preregistration, config, diagnostic script, original v1 verifier, model,
  original core and Phase 1 summary inputs (canonical LF text hashes; dataset and
  archive manifest raw SHA256).
- [`diagnostic_manifest_attempt1.json`](diagnostic_manifest_attempt1.json),
  [`attempt1_error.txt`](attempt1_error.txt) and
  [`history_fits_attempt1_partial.csv`](history_fits_attempt1_partial.csv):
  preserved first attempt. It failed before producing valid diagnostic outputs
  because 3-repetition short forward timing quantized to 0.0 CPU under the
  Windows process-time tick. Fixed before rerun by increasing fixed repetition
  counts and adding a positive-timing guard; no outcome, threshold or scientific
  design was changed.
- [`verification_v1_fail.json`](verification_v1_fail.json) /
  [`verification_v1_fail.csv`](verification_v1_fail.csv): preserved v1 verifier
  FAIL (two verifier-only bugs: Windows backslash vs POSIX manifest paths; and
  expected 36 proxy rows instead of 72).
- [`verification.json`](verification.json) /
  [`verification.csv`](verification.csv): independent verifier v2 **PASS 11/11**
  ([`../../src/phase1_diagnostic_verify_v2.py`](../../src/phase1_diagnostic_verify_v2.py)).
  It checks manifest hashes, all 5,042 archive files unchanged, no new records
  or checkpoints (180/4,860), all runs `ok` at 6,000, Phase 1 gate still FAIL,
  independent recomputation of 180 OLS fits and 72 proxy pairs/cells, fixed
  20-row microbenchmark design/arithmetic/checkpoint hashes, and the frozen
  decision rule.
- Outputs: [`diagnostic.json`](diagnostic.json),
  [`history_fits.csv`](history_fits.csv), [`microbench.csv`](microbench.csv),
  [`proxy_pairs.csv`](proxy_pairs.csv) (72 rows = 36 pairs x 2 comparators),
  [`proxy_cells.json`](proxy_cells.json) (12 cells with per-cell conditions).

Runtime: 206.39 process CPU seconds, 209.61 wall seconds on one worker; temporary
serialization files were written outside the archive and removed. `history_fits_attempt1_partial.csv`
is an archived failed-attempt artifact and is not an input to any result.

## Reproduction

From `research/adaptive_self_organization/`:

```powershell
python src/phase1_diagnostic.py --freeze       # already frozen; refuses if diagnostic.json exists
python src/phase1_diagnostic.py                # reruns diagnostic (~3.5 min CPU)
python src/phase1_diagnostic_verify_v2.py      # independent verification (PASS)
```

The full archive remains external at `~/ARC_Library/ARC_AOS_phase1_v1`; its
checksums are in the Phase 1 `archive_manifest.csv`. Any cheaper activation
kernel or new method is a **new preregistered version** with a new run counter,
not a modification or rescue of this diagnostic or Phase 1 v1.
