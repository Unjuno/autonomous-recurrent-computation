# ARC-AOS Phase 1 v1 — activation adaptation exploration

Status: **RUNNING (180-run exploration launched after Phase 0 numerical PASS and pre-run hash freeze)**.

## Scope

This directory publishes the executable protocol and results for the preregistered
Phase 1 study in [`../../preregistration/PHASE1_V1.md`](../../preregistration/PHASE1_V1.md)
and [`../../configs/phase1_v1.json`](../../configs/phase1_v1.json).  The original
`arc/core.py` is unchanged.  Adaptive activation corrections are confined to this
separate ARC-AOS comparison series.

The study compares five methods A0 (original), A1 (one shared learned 8-coefficient
compact spline correction), A2 (per-neuron learned correction), A3 (per-neuron fixed
random correction), and A4 (original activation at near-parameter-matched widths
18/32/60) on three widths (14/28/56), four task families (polynomial, nonpolynomial,
recurrent, mixed), and three seeds: 180 runs.

Each run trains for 6000 updates with batch 32, FP64 NumPy, Adam lr 0.001,
betas 0.9/0.999, epsilon 1e-8, joint gradient-norm clip 1.0, and evaluates full
train/validation at updates 0, 50, 100, 250, then every 250 through 6000.
The gate is all-output validation NMSE <= 0.01.  Primary cost is per-process CPU
seconds from before per-run data loading/initialization through the first gate's
evaluation, diagnostics and checkpoint serialization.  Final held-out test is
evaluated only at the final checkpoint and excluded from acquisition cost.

The selection, censoring, paired-ratio and ranking rules are fixed in
[`../../reports/DESIGN_AUDIT.md`](../../reports/DESIGN_AUDIT.md) sections 7-8.
No threshold is changed after seeing outcomes.

## Reproducibility

- Frozen file and dataset hashes: [`phase1_manifest.json`](phase1_manifest.json)
  (text files hashed after CRLF-to-LF normalization; dataset hashed as raw bytes).
- Runner: [`../../src/phase1_runner.py`](../../src/phase1_runner.py)
- Preregistered selection analysis: [`../../src/phase1_analyze.py`](../../src/phase1_analyze.py)
- Independent consistency verifier: [`../../src/phase1_verify.py`](../../src/phase1_verify.py)
- Confirmation runner/verifier prepared for a later stage:
  [`../../src/phase1_confirm.py`](../../src/phase1_confirm.py),
  [`../../src/phase1_confirm_verify.py`](../../src/phase1_confirm_verify.py)

Full checkpoints at every scheduled check, per-run records, and the generated
dataset are kept in the local archive `~/ARC_Library/ARC_AOS_phase1_v1` (outside the
git tree because `.npz` artifacts are intentionally not committed).  The run is
deterministic from the frozen manifest hashes, seeds and code; GitHub publishes
code, hashes and aggregate tables.

Phase 0 documentation audit retained a FAIL for the nonpolynomial `abs(v)` target
of the degree-24 Chebyshev capacity reference (`validation NMSE 0.001337` vs
criterion `0.001`); this is not a Phase 0 numerical-gate failure and is preserved
as a task-difficulty observation rather than hidden or threshold-adjusted.

## Results

Not yet complete; tables and independent verification will be added here after all
180 runs finish.  Preliminary exploration outcomes are not interpreted before the
full preregistered set is frozen.
