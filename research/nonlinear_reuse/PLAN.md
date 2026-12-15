# Nonlinear coefficient capacity and compositional transfer

Date: 2026-12-15 Asia/Tokyo. Baseline commit: d88c382a0592202f9cce76b9206348d219532017.
This plan is frozen before the study's learning runs. A 100-update engineering timing smoke test (seed 123, no validation selection) preceded this plan. No learning hyperparameter search is performed.

## Frozen architecture and hypothesis

Use the existing arc/core.py without edits: one-shot two-coordinate input, dense trainable shared W, bounded C1 activation, fixed differential readout at coordinates 12/13, synchronous updates, no bias or hidden supervision. All N² entries are trainable from random orthogonal initialization. Analytic sparse teachers certify realizability only and are never used as student initialization or masks.

H1 (algebraic): a finite Taylor-coefficient map has local dimension at most N²; at horizon two, with d input coordinates, the combined linear/quadratic coefficient map can attain d+d(d+1)/2 when N>=d+2. Prove before interpreting rank experiments. Additional shared-feature/time construction is a lower bound, not a minimal circuit or learned sharing theorem.

H2 (exploratory transfer): on a fixed new target 0.5*u^4 at time3, related pretraining on 0.5*u² at time2 reduces acquisition updates compared with both scratch and equally budgeted unrelated pretraining on 0.5*v² at time2. This is a test of transfer, not a proof of causal nonlinear reuse.

H3 (retention): adding equally weighted old-output reward can retain the old function while acquiring the new one; cost is measured separately from target-only transfer.

H4 (continuation diagnostic): training related outputs at times2/3 may extend to the unrewarded composed target 0.5*u^8 at time4. Evaluate only on final test; never use this signal for fitting or checkpoint selection. Passing is NMSE<=0.01. Failure is not an impossibility theorem or a test of all compositional generalization.

## Data and preregistered conditions

Raw inputs are independent uniform[-1,1]^2, placed at coordinates0 and1; all other initial entries zero. 2048 train, 512 validation, 2048 test inputs. Exploration dataset seed2026121501, new confirmation dataset seed2026121601. No exact shared examples between splits. Targets computed by direct real formulas, peak0.5. The source tasks have identical population distribution, variance and analytic depth. The new target and its evaluation inputs are identical across every condition.

Exploration: N=14,28,56,112; three paired seeds2026121511..13. Confirmation (fixed now, not selected from exploration): N=14,56; five new paired seeds2026121611..15. Each width/seed has two 1000-update source pretraining segments and seven 6000-update acquisition segments:

1. source_related: u² at time2, 1000 updates.
2. source_unrelated: v² at time2, 1000 updates.
3. scratch_target: new target only from common initial W.
4. transfer_related: new target only from source_related final W.
5. transfer_unrelated: new target only from source_unrelated final W.
6. joint_related: both u²/time2 and u⁴/time3 from common initial W.
7. joint_unrelated: both v²/time2 and u⁴/time3 from common initial W.
8. retain_related: both related source and new target from source_related final W.
9. retain_unrelated: both unrelated source and new target from source_unrelated final W.

Total:108 exploration and90 confirmation segments,198 training segments (44 source,154 acquisition). Segments share initializations/pretraining and are not198 independent statistical observations. Each dataset/width has paired minibatch sequences; no claim of identical initial matrices across widths. Related/unrelated source matrices are initially identical, rather than manually permuted or specialized.

## Optimizer, gates and stopping

FP64 NumPy BPTT of training-variance-normalized output MSE, Adam lr0.001, betas0.9/0.999, epsilon1e-8, global gradient norm clip1, batch32. QR-orthogonal dense initialization, gain1. QR signs corrected by diagonal of R. Reset Adam state at every acquisition phase; transfer carries only W. Horizon3 even for the source phase, to keep the same computation schedule. Existing core zero-based output columns1/2 correspond to internal times2/3.

No early stopping. Fixed1000/6000 updates unless non-finite weights/loss or execution environment failure; save and classify any failure. Primary gate is first observed validation NMSE<=0.01 for every actively rewarded output. Also record target-only gate, final independent test gate, and any loss of a previous validation pass. Checkpoints at0,25,50,100,200,400,750,1000,1500,2000,3000,4000,5000,6000 within phase, plus exact equal-MAC checkpoints375 and93 where applicable. Record source and target errors even when not rewarded. Keep all checkpoint weights; test evaluation only at final weights, except independent verification can recompute fixed checkpoints without selection.

Gate crossings are interval-observed. Report median of censored hitting times correctly: never replace a missing crossing with the update cap as a success. Final test NMSE and ranges are separate from first crossing.

H2 descriptive PASS requires, at each evaluated width: all relevant source pretraining segments pass their source test; all three target-only conditions have >=2/3 exploration or>=4/5 confirmation final target passes; median related target acquisition time is at most0.8 times both comparison medians; at least2/3 or4/5 paired related times are strictly smaller than both comparators. If censored medians prevent deciding inequalities, UNCERTAIN; otherwise a violated condition is FAIL. No significance claim from this descriptive gate. H3 reports all-output gate counts and retained old-test gate after acquired-source conditioning. H4 reports test gate counts. Width-growth benefit is not asserted from two confirmation widths; costs and effect ratios are reported explicitly.

## Compute and geometry

Report acquisition updates and source-inclusive total updates separately. Main training proxy=3*batch*N²*T*updates MAC; it includes forward, state-adjoint and weight-gradient matrix products, excludes activation, Adam, QR, metrics, diagnostics and storage. Actual complete phase time is also recorded; simultaneous workers make these times unsuitable for isolated hardware benchmarks. Record computation batch, precision, BLAS/thread pools, hardware, package versions and clock availability.

Equal-update comparison: final6000 acquisition updates (plus1000 source for transfer). Equal total-MAC comparison: budget of6000 acquisition updates at N14; evaluate floor(6000*(14/N)^2) total updates, subtracting1000 source updates for transfers. When the source already exceeds budget, mark not available; do not grant free pretraining. Within each width, compare a transferred5000 acquisition checkpoint+1000 source with a joint/scratch6000 checkpoint. Evaluation checkpoint grid includes these values.

At initial, source-final and acquisition-final weights, use a fixed held-out64-input probe to measure old-output Jacobian singular values at relative cutoffs1e-8 and1e-3, stable rank and entropy effective rank; loss-gradient cosine, projected new-gradient squared fraction, and the isotropic reference1-rank/P. Scale is fixed by per-output training variance. Numerical rank is not exact function-space dimension. Save full singular spectra and relevant probe indices. Diagnostics do not modify training.

State intervention is diagnostic only: directions in the nullspace of the fixed current readout, norm-matched random controls, and centered finite differences of the next output. It can establish hidden causal influence while preserving the current output; it cannot alone establish algorithm reuse or a particular learned circuit.

## C/U: alternatives and uncertainty

Related transfer may reflect input relevance, target correlation, conditioning or dynamical stabilization rather than reuse of a learned square. Retention conditions impose different joint constraints in related and unrelated groups; never pool their comparison with target-only transfer. A later linear-source control would distinguish input relevance from nonlinear source reuse. Width changes initialization distributions and Adam parameterization as well as redundancy. Finite validation/test samples, seed variability, grid-observed/censored crossings, saturation, finite precision, rank thresholds and concurrent runtime noise are major uncertainty sources. No normal confidence claim or universal law is inferred. Median/range and paired values are mandatory. Future K-scaling and other teacher families remain open.

## Independent verification and storage

1. Verify analytic teacher outputs against direct target formulas on corners, random inputs and all datasets using two implementations.
2. Verify BPTT and Jacobian directional derivatives with centered finite differences.
3. Recompute saved checkpoint metrics and gate times with independent forward code; selected independent optimizer replay is desirable if budget permits.
4. Re-run the previous scaling construction and verify original three archive SHA256 values.
5. Save README.md, PLAN.md, full scripts, requirements.txt, environment.json, initial/final/checkpoint weights, datasets/seeds, histories, summary.csv, runs.csv, verification.csv, SHA256SUMS.txt. Publish a new study directory without deleting old studies. Full artifacts are a separate Library ZIP; never claim it is in GitHub unless actually uploaded.

ERROR CHECK: all states, parameters, inputs, target values, coefficient counts and MAC counts are dimensionless; elapsed time is seconds. Expected result is allowed to be negative. Confirmation specification precedes all study learning results.
