# Phase 1 v1 — initial exploration and fresh confirmation preregistration

Status: fixed before any task-learning outcome. Date2026-12-15 Asia/Tokyo. Model/data seed numbers are integer identifiers, not actual future experiment dates. Authority: approved ROADMAP.md. Exact values: configs/phase1_v1.json. Freeze SHA256 of plan, config, engine, runner, verifier and data before launching.

## H
An eight-coefficient neuron-specific compact spline correction (A2) reduces total measured CPU cost to an all-output validation NMSE<=.01 gate by at least30% versus both the fixed original (A0) and its nearest parameter-count control(A4), without sacrificing final held-out quality. Comparison with A1/A3 diagnoses specificity but does not establish circuit reuse. This experiment does not test phases2–6.

## Variables and domains
|Symbol|Meaning/definition|SI unit|Domain/assumptions|Type|
|N|student width|1|14,28,56 or matched18,32,60|integer|
|P|number of trainable scalar parameters|1|A0/A3/A4:N²;A1:N²+8;A2:N²+8N|integer|
|u,v|raw independent inputs|1|Uniform[-1,1]|real random scalars|
|h0|one-shot initial state|1|coordinates0,1 are.5u,.5v; all others0|vector|
|r_k|teacher recurrence scalar|1|r_-1=.5v,r_0=.5u; nonnegative later integer index|real scalar|
|y,hat_y|target and predicted scalar output|1|three active times2,4,6|real scalars|
|V_train|training target population-form variance estimate|1|strictly positive, ddof0|real scalar|
|n|evaluated example count|1|positive integer|integer|
|c_A,c_B|observed CPU seconds through the first gate forA2/comparator|s|only for an observed event|real scalar|
|d_B|administrative-censor CPU duration|s|comparator finished6000 without a gate|real scalar|
|R|conservative upper bound on paired acquisition-cost ratio|1|observed event numerator or+infinity|extended real|

## Tasks (three independent output functions jointly learned per family)
Raw u,v are uniform[-1,1]; input embedding scales them by.5 but targets use raw coordinates. All families output at internal times2,4,6 and have horizon6.
|Family|time2|time4|time6|
|polynomial|.5u²|.5uv|.5u³|
|nonpolynomial|.5sin(pi u)|.5abs(v)|.5u/(1+v²)|
|recurrent|r2|r4|r6|
|mixed|.5u²|.5sin(pi u)|r6|
Teacher recurrence: r_(k+1)=.7r_k+.2r_(k-1)+.2r_k*r_(k-1). If both arguments have absolute value<=.5, the next has absolute value<=.35+.1+.05=.5. Induction from the two initial scalars proves boundedness. All tasks vanish at the origin. Values and powers are dimensionless, and every recurrence term is dimensionless. The recurrence has an explicit analytic target, not a teacher signal supplied to student hidden states.

Task input-output feasibility is additionally checked with a sufficiently capacious fixed Chebyshev-feature linear reference, trained on train data only. Such a reference is not an exact same-width ARC realization theorem. Polynomial/recurrence outputs are finite polynomials; periodic/absolute/rational targets are approximation tasks. Identity/cumulative-sum sanity references are not counted as evidence for novel self-organization.

## Methods and pairing
A0: unmodified original activation. A1: one shared learned correction. A2: independently learned correction per neuron. A3: fixed heterogeneous coefficients from independent Normal(0,.05²), without any learning/projection/fusion. A4: original activation atN18/32/60, nearest squared widths to A2's308/1008/3584 trainable parameters; each A4 overshoots by16. Stored A3 coefficients count in storage even though not trainable.

A0/A1/A2/A3 share exactly the same initial dense orthogonal W for a given width+seed. W is Gaussian QR with sign-corrected diagonalR, gain1. A4's larger W uses the same seed but cannot share an identical matrix. All use identical raw data and reset batch RNGseed+900000, so minibatch indices match by seed across methods and families. A3 coefficient RNG isseed+300000. Learned corrections initialize atzero and initially reproduce ARC exactly.

Use unchanged original loss_grad/rollout for timed A0/A4, avoiding an artificially slower baseline. Adaptive engine forA1/A2/A3; A3 omits unused coefficient-gradient contractions. Joint global gradient clipping includes only trainable W andc. A3 coefficients and their optimizer state are not updated. No post-hoc optimizer selection or coefficient constraints.

## T and costs
180 exploration runs=5methods*3widths*4families*3seeds. One stage's dataset is reused across its seeds; this does not create independent datasets. Fresh confirmation has fresh raw data and8 fresh seeds, all5 methods at at most one selected width+family(40runs). Major confirmation, only after an intermediate PASS, uses20 further fresh seeds and data, all5 methods(100runs). Overall2000-run ceiling still applies.

Every run executes6000 updates unless a numerical failure occurs. Validation checks at0,50,100,250 then every250. No early stopping on success. Each check evaluates full train andvalidation, records fixed32-validation-row diagnostics (activation support occupancy, slope signs/amplitude,state amplitude,coefficient norms), saves W,c,Adam state and RNG, then records CPU andwall cumulative costs. First gate and later loss of gate are separate fields.

Primary cost is elapsed **per-process CPU seconds** from immediately before per-run data loading/initialization through the gate's evaluation, diagnostics and parameter-checkpoint serialization. This includes spline evaluation, backward pass andAdam. It excludes final-test evaluation, which occurs only at the end, and common development/verification costs; these and full research expenditure are separately reported. Per-process CPU avoids treating scheduler waiting in3-worker exploration as computation. Fresh confirmation uses1worker. Both CPU andwall are retained; these are implementation measurements, not hardware-independent complexity bounds. Report leading dense MAC and scalar spline-operation components separately; MAC alone is never called totalcost.

All-input prediction/gradient finiteness is checked. Numerical failure is recorded with last complete step/checkpoint and failure reason. It is not an administrative censor. The final test is not used for run scheduling, width/family selection or reward adjustment. First-validation-hit cost with final-test guard does not establish the early checkpoint's held-out quality or reduce actual full6000-run expenditure.

## D: censoring and deterministic selection
For A2 with observed gate and comparator with observed gate, R=c_A/c_B. If comparator is administratively censored at6000, its true hitting cost exceedsd_B, so R=c_A/d_B is a conservative upper bound only, not an imputed hitting time. With no A2 gate, numerical failure, unknown comparator timing, or invalid timing, R=+infinity for advancement decisions. Certified cheaper means R<1. Medians/ranges of right-censored event times are reported as intervals or >cap; cap is never relabeled as a hit.

Absolute hard filter: both A0 andA4 have observed/censor median gate-update lower bounds>=2000. Eligible cell also requires A2 3/3 observed gates and3/3 finalvalidation all-output passes; versus EACH comparator at least2/3 certified cheaper pairs and median paired R<=.70. Eligibility uses no test result.

Rank eligible width-family cells by: descending minimum comparator censor count; descending summed comparator censor count; descending minimum comparator median gate-update lower bound; ascending worst-of-two median paired R; ascendingN; fixed family order polynomial,nonpolynomial,recurrent,mixed. Select at most the first cell. Empty set means initial exploratory gateFAIL, not silent relaxation or advancement toPhase2.

At fresh8 confirmation require A2 finaltest success>=7/8 and no fewer than either A0/A4; versus EACH comparator median paired R<=.70 and>=6/8 certified cheaper pairs. Major20 analogue: finaltest success>=18/20 and no fewer than comparators, median paired R<=.70 and>=16/20 paired improvements. These preserve the approved30%/6of8/16of20 criteria, with explicit quality safeguards. Median of paired ratios is the preregistered ratio statistic; separately report marginal cost medians because they differ. P-values/sign tests are descriptive, not substituted gates.

## C and U
Alternative explanations: parameter count; shared global activation improvement rather than per-neuron specialization; fixed-random initialization differences; gradient-scale effects; implementation overhead; finite validation noise; higher-degree local expressivity; task geometry. A1/A3 andA4 quantify these, but this experiment does not identify a specialized circuit.

Uncertainty: interval-censored first-crossing time, administrative censoring, smallseed sample, shared stage dataset, clock/CPU variability, all-output threshold sensitivity, implementation-specific runtime. Report bootstrap paired summaries only if identified; no false precision or invented combined uncertainty. No seed is dropped for poor learning.

## Negative-result continuation
If initial exploration fails, freeze its results and diagnose numerical stability, basis-domain occupancy, per-step cost and whether observed step savings are overwhelmed by function evaluation. A bounded follow-up gets a separate plan and run counter; it cannot change this initial verdict. Only confirmed advantages can enter downstream causal-sharing claims. Maximum6000 here is not silently extended to12000.
