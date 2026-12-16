# ARC-AOS Phase 1 v1 — activation adaptation exploration

Status: **COMPLETE; exploratory gate FAIL (0/12 eligible cells, no cell selected).**
All 180 preregistered runs completed (`ok`), all 4,860 scheduled checkpoints exist,
and the post-run independent consistency verifier v2 passed 15/15 checks. The
verifier's initial v1 FAIL (a 5.55e-17 floating-point evaluation-order mismatch in
independent polynomial targets) is preserved verbatim; see below. Fresh
confirmation (40 runs) and major confirmation (100 runs) were **NOT_RUN** because
the frozen exploratory gate failed. The full result report is
[`../../reports/PHASE1_RESULTS.md`](../../reports/PHASE1_RESULTS.md).

## Frozen result in brief

- `A2` (per-neuron learned correction) passed validation and final test in 36/36
  runs; `A1` 34/36; `A0` (original), `A3` (fixed random heterogeneity) and `A4`
  (matched-parameter original) each 27/36. All 9 nonpolynomial runs were censored
  by update 6,000 for each of A0/A4/A3, while A2 passed all 9.
- Despite fewer updates to the validation gate on hard tasks, **A2 was never
  certified cheaper than either A0 or A4** (0/36 certified-cheaper pairs against
  each). Median paired full-run CPU ratio was 7.94x A0 and 7.33x A4. Per-step
  spline/adaptive-engine evaluation cost overwhelmed update savings; even A2
  first-hit CPU exceeded the full 6,000-update CPU of both baselines in all
  nonpolynomial cells.
- No numerical failures occurred. Diagnostics show states overwhelmingly inside
  the spline support (minimum inside `[-3,3]` fraction 0.99860 for A2 across all
  scheduled checkpoints); learned corrections introduced only limited
  negative-slope fractions (max 0.0312 for A2) and bounded coefficients. No
  circuit-sharing or efficiency claim is made.

## Scope and frozen protocol

This directory publishes the executed protocol and results for the preregistered
Phase 1 study in [`../../preregistration/PHASE1_V1.md`](../../preregistration/PHASE1_V1.md)
and [`../../configs/phase1_v1.json`](../../configs/phase1_v1.json). The original
`arc/core.py` is unchanged. Adaptive activation corrections are confined to this
separate ARC-AOS comparison series.

Five methods A0 (original), A1 (one shared learned 8-coefficient compact spline
correction), A2 (per-neuron learned correction), A3 (per-neuron fixed random
correction), and A4 (original activation at near-parameter-matched widths
18/32/60) were evaluated on three widths (14/28/56), four task families
(polynomial, nonpolynomial, recurrent, mixed), and three seeds: 180 runs.

Each run trained for 6,000 updates with batch 32, FP64 NumPy, Adam lr 0.001,
betas 0.9/0.999, epsilon 1e-8, joint gradient-norm clip 1.0, and evaluated full
train/validation at updates 0, 50, 100, 250, then every 250 through 6,000. The
gate is all-output validation NMSE <= 0.01. Primary cost is per-process CPU
seconds from before per-run data loading/initialization through the first gate's
evaluation, diagnostics and checkpoint serialization. Final held-out test was
evaluated only at the final checkpoint and excluded from acquisition cost. The
selection, censoring, paired-ratio and ranking rules were fixed in
[`../../reports/DESIGN_AUDIT.md`](../../reports/DESIGN_AUDIT.md) sections 7–8 and
were not changed after observing outcomes.

## Published files

- [`phase1_manifest.json`](phase1_manifest.json): pre-run frozen hashes of plan,
  config, engine, runner, verifier, audit reports and original core; dataset raw
  SHA256. Text hashes are canonical LF-normalized bytes; dataset is raw bytes.
- [`runs.csv`](runs.csv): one row per run with outcomes, timings, statuses and
  final metrics; [`histories.csv`](histories.csv): 4,860 scheduled-check rows with
  CPU/wall, full NMSEs, gate flags and fixed-probe diagnostics.
- [`analysis.json`](analysis.json): full analysis including all 12 candidate
  cells and ranking keys; [`selection.json`](selection.json): compact selection
  result (`exploratory_gate: FAIL`, `selected_cell: null`).
- [`verification_v1_fail.json`](verification_v1_fail.json) and
  [`verification_v1_fail.csv`](verification_v1_fail.csv): preserved original
  verifier FAIL (one check: polynomial target `0.5*u**3` vs `0.5*u*u*u` differs
  by 5.55e-17; no raw data, seed, model or checkpoint affected).
- [`verification.json`](verification.json) and [`verification.csv`](verification.csv):
  post-run verifier v2 PASS (15/15). v2 compares independently regenerated targets
  with a predeclared FP64 rounding tolerance 1e-15 while keeping all raw draws
  bit-exact and every other check unchanged; the frozen manifest still passes.
- [`environment.json`](environment.json): CPU/OS/Python/NumPy/SciPy/BLAS and
  concurrency metadata recorded for the exploration.
- [`archive_manifest.csv`](archive_manifest.csv): path, bytes and SHA256 for all
  5,042 full-archive files (4,860 `.npz` checkpoints, 180 run JSON records,
  dataset, environment).

Full per-run records and `.npz` checkpoints are kept external to GitHub at
`~/ARC_Library/ARC_AOS_phase1_v1` (170 MB) because `.npz` artifacts are not
committed. The archive is reproducible from the frozen manifest hashes, seeds and
code; GitHub publishes code, hashes, aggregate tables and independent verification.
The external archive manifest hashes are recorded in `archive_manifest.csv`.

## Reproducibility commands

From `research/adaptive_self_organization/`:

```powershell
python src/phase1_verify_v2.py          # post-run consistency verifier (PASS)
python src/phase1_analyze.py            # recompute analysis/selection from records
# Re-run the complete exploration (only if archive absent; 3 workers, ~15 min wall):
python src/phase1_runner.py --workers 3 --resume
```

Frozen run scripts: [`../../src/phase1_runner.py`](../../src/phase1_runner.py),
[`../../src/phase1_analyze.py`](../../src/phase1_analyze.py),
[`../../src/phase1_verify.py`](../../src/phase1_verify.py) (v1, preserved),
[`../../src/phase1_verify_v2.py`](../../src/phase1_verify_v2.py) (v2, post-run).
Confirmation scripts [`../../src/phase1_confirm.py`](../../src/phase1_confirm.py)
and [`../../src/phase1_confirm_verify.py`](../../src/phase1_confirm_verify.py)
were prepared but not executed because the exploration gate failed.

## Failed gate and continuation

The exploratory gate FAIL is final for v1. Per the preregistration's negative-result
continuation, no confirmation or Phase 2 learning is authorized. Only a separately
preregistered bounded diagnostic of numerical stability, basis-domain occupancy,
per-step cost decomposition and the dominance of function evaluation over step
savings is permitted; it cannot change this verdict. Phase 0's negative capacity
observation for nonpolynomial `abs(v)` at degree-24 Chebyshev features
(`validation NMSE 0.001337`) remains preserved in
[`../phase_00_validation/`](../phase_00_validation/).
