# Linear-source control: preregistered follow-up

Research date: 2026-12-15 (Asia/Tokyo). This follow-up is specified after the main nonlinear_reuse study, before any learning run in this directory. It is an independently seeded targeted control, not a claim that the original hypothesis included this control prospectively. The parent study's PLAN.md and experiment.py remain unchanged.

## Purpose and H

The main study compares a source square on the relevant input with a square on a different input. That contrast can reflect attention to the relevant input through dense recurrent weights, without demonstrating reuse of nonlinear computation. Add a source linear function of the relevant input, maintaining the fixed ARC architecture and equal source training budget.

Primary descriptive hypothesis H: related-square pretraining yields a median observed validation target acquisition time at least 20% below relevant-linear pretraining, with strictly fewer updates in at least 4 of 5 paired seeds. Both source conditions must have 5/5 final source test passes, and both corresponding target-transfer conditions must have at least 4/5 final target test passes. Scratch and unrelated-square transfer are reference conditions, reported separately.

This is a control for a proposed reuse mechanism, not a copy-task performance study. If relevant-linear pretraining is similarly or more beneficial, input relevance remains a sufficient alternative explanation for the observed transfer benefit. Even a primary PASS would not independently prove that a learned squaring subcircuit is reused.

## Fixed architecture and analytic feasibility

Use the existing arc/core.py unchanged: one-shot input at coordinates 0 and 1, one dense shared trainable matrix, the prescribed bounded C1 activation, synchronous updates, and the fixed difference of coordinates 12 and 13 divided by sqrt(2). No biases, trainable heads, recurrent input injections, masks, hidden supervision, or prescribed student modules.

Raw inputs u and v are independent uniform[-1,1]. Source outputs at internal time 2 are:

- square: 0.5 times u squared;
- linear: 0.5 times u;
- unrelated: 0.5 times v squared.

The common new target is 0.5 times u to the fourth power at internal time 3. Source feasibility is certified by sparse analytic witnesses, never used to initialize or constrain students. For the linear source, two hidden states at time 1 have preactivations plus/minus u/2; four outgoing connections send their difference, scaled by 0.5/sqrt(2), to the positive output and its negative to the negative output. This uses six nonzero entries and stays within the central activation interval on the complete input domain. Independent verification must check this witness before learning.

All states, inputs, weights, outputs, losses, update counts, and MAC counts are dimensionless (SI unit 1). Elapsed times have SI unit seconds. N denotes width (56), B minibatch size (32), T recurrent horizon (3), and U update count (1000 or 6000); these are integer scalars. The operation-count proxy is 3*B*T*N*N*U MAC, covering three dense products per recurrence update during BPTT but excluding activations, optimizer operations, metrics, and storage.

## T: frozen data, pairing, optimizer, and budget

- Width: 56 only. Five fresh paired initialization/minibatch seeds: 2026121711 through 2026121715.
- Fresh data seed: 2026121701. Generate 4608 independent uniform[-1,1] two-variable inputs, with the first 2048 for training, the next 512 for validation, and the final 2048 for test. Check no duplicate rows across splits. One dataset is shared by paired conditions and seeds.
- Each seed uses one common dense QR-orthogonal initialization of gain 1. Correct QR column signs using the diagonal of R.
- Three independent source training phases from that initialization, each 1000 updates.
- Four acquisition phases, each 6000 updates: scratch, transfer from square, transfer from linear, transfer from unrelated square. Acquisition rewards only the common new target. Carry W from sources, reset all Adam state.
- Total: 15 source and 20 acquisition phases, 35 phases. These share initializations/data and are not 35 independent observations.
- FP64 NumPy BPTT, batch 32, Adam learning rate .001, betas .9/.999, epsilon 1e-8, global gradient norm clip 1. Horizon remains 3 even for source training.
- Normalize each source MSE by its own training-target variance. The fourth-power target's training variance and all evaluation inputs are identical across acquisition conditions.
- Each phase resets its minibatch generator to its paired seed plus 900000. This intentionally reproduces the parent study's paired data-order convention.
- No early stopping. Stop a phase only for a nonfinite numerical failure or external execution failure, saving and reporting it without changing thresholds.
- Store metrics and weights at updates 0,25,50,93,100,200,375,400,750,1000,1500,2000,3000,4000,5000,6000, restricted to the phase budget. These are the parent's checkpoint marks at this width, with common marks retained for all conditions.
- Test data are evaluated only on the final phase weights. Checkpoint selection is based on validation first crossing only; test is never used for fitting or selection.

## D: decision rules and censoring

A source or target passes when its NMSE is at most .01. First observed validation crossing defines acquisition time. Missing crossings are right-censored beyond the phase budget; do not substitute the budget as a successful hit. Report every paired time and each group median and range with censoring visible.

Primary PASS requires every condition in H. A numerically determined violation of any necessary condition is FAIL. If censoring leaves the median comparison or the count of strict paired wins unresolved and no other criterion already fails, report UNCERTAIN. Never declare a paired win when both times are censored. A finite square time beats a censored linear time; a censored square time loses to a finite linear time. If square has fewer than 4 certain wins but could reach 4 using doubly censored pairs, the paired criterion is unresolved.

Report source-inclusive costs as well as acquisition-only costs. The two compared transfer groups each pay 1000 source updates. Scratch pays none. Also compare transferred 5000-acquisition checkpoints plus 1000-source updates with scratch 6000 checkpoints at equal total update/MAC budget. No cross-width scaling claim follows from this single-width control.

## C: competing explanations

Input relevance, source-target distributional similarity, correlation of square and fourth power, conditioning, and dynamic stability can all affect transfer. Linear-source control addresses one key confound; it does not eliminate all of them. Even/odd parity and target curvature differ between linear and square source tasks. A square advantage could therefore reflect task similarity without a reusable internal algorithm. An equally helpful linear source supports an input-relevance explanation but does not establish that no nonlinear reuse occurred.

## U: uncertainty and provenance

Main sources: five-seed variability, one fresh shared dataset, finite test sample, interval-observed first crossing, right censoring, normalization, recurrent saturation, finite precision, and concurrent runtime noise. Use medians/ranges and paired values. No Gaussian error bars, combined measurement uncertainty, or statistical significance claim are justified by this descriptive design; a calibrated coverage factor is not assigned.

Record CPU, precision, batch, NumPy/BLAS versions, worker count, threads, clock availability, execution time, script/core/plan hashes, and actual seeds. Effective clock is unmeasured unless specifically measured during the workload. Concurrent elapsed phase times are not isolated hardware benchmarks.

## Verification and artifacts

Before learning, use an independent forward implementation and scalar arithmetic to check all three source witnesses, in particular the new linear source, against direct formulas. Verify a BPTT directional derivative with centered finite differences.

After learning, independently recompute every saved checkpoint's train/validation NMSE, first crossing, and final test metrics, and compare with the stored records. Save source and acquisition initial/final weights, Adam state, every checkpoint, input dataset/seed, histories, runs.csv, summary.csv, verification.csv, environment.json, requirements.txt, README.md, and SHA256SUMS.txt. The root agent handles GitHub and Library publication. Existing study files are not modified.

ERROR CHECK: the inference recurrence and readout are unchanged; only the source output reward differs. The new target is identical in every acquisition condition, and all source compute is charged explicitly.
