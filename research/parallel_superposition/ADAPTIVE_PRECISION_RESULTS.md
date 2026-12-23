# Adaptive virtual high precision in Original ARC
2026-12-23 JST. Follow-up to IDEAL_TRAIN_RESULTS.md. **112 new trainings** (6 calibration, 96 FP16 independent confirmation, 10 FP32 supplemental); six calibration fits separately repeated for archival check. Width14, fixed 196 parameters, 49 synchronous updates, fixed outputs t48/t49. Task S: square/fourth-power, task I: independent squares. Analytic witnesses verified max absolute error 1.388e-16 each. No architecture changes, no inference-time precision selection. FP16 normal deployment defined as dtype of W, internal states and explicit difference readout (see literal core verification below), FP32 supplemental. FP64 master W, GN solve and time-summed Jacobian, without extra supervision. Training-only intervention replays from unchanged initial input with high precision at selected whole attempts or internal times. Every candidate accepted only by ordinary inference loss. Final 30 training attempts ordinary for all groups. Separate calibration and confirmation seeds. Protocol: ADAPTIVE_PRECISION_PLAN.md, ADAPTIVE_AUDIT_PLAN.md.

## Detector derivation
All quantities dimensionless except measured seconds; indices are integers. | symbol | definition | type |
|---|---|---|
| N,T,t,k | width, horizon, transition index, output time | integers |
| W | fixed shared matrix on a trajectory | real NxN matrix |
| F | ideal map h→phi(Wh) | R^N→(-1,1)^N |
| h_t, a_t | reference and ordinary states at time t | real N-vectors |
| eta_t | a_(t+1)−F(a_t), local ordinary numerical defect (FP64 shadow approximates F) | real N-vector |
| e_t | a_t−h_t | real N-vector |
| J_t | diag(phi'(Wa_t))W | real NxN matrix |
| r | fixed difference readout vector, Euclidean norm 1 | real N-vector |
| g_(k,t) | readout sensitivity at output time k, backpropagated to state t and normalized by teacher SD | real N-vector |
| sigma_k | positive training SD of output target k | positive real |
| S, R | risk sum and ratio to residual RMS with floor .03 | nonnegative real |

By Taylor expansion F(a_t)−F(h_t)=J_t e_t+O(||e_t||²) near a_t (phi is C1 and derivative Lipschitz), so e_(t+1)=J_t e_t+eta_t+O(||e_t||²). Recursing linearly yields a sum of initial-state error propagated through the Jacobians plus one term for each local defect propagated through subsequent Jacobians. For each output time k, g_(k,k)=r/sigma_k and g_(k,t)=J_t^T g_(k,t+1). Hence the signed first-order contribution from defect eta_t is g_(k,t+1)^T eta_t. For detector calculation, use ordinary derivatives and FP64 products on eight probe samples; rho_t=max over k of RMS(g_(k,t+1)^T eta_t) with terms after the output time set to 0. S=sum_t rho_t; R=S/max(probe residual RMS,.03). Correct unit 1, r and g vectors match eta vector dimension. S is an indicator, not a rigorous bound on nonlinear true error. Predicted signed sum includes the initial input cast error; it omits explicit readout rounding, and errors may cancel. FP64 shadows are numerical references (not exact arithmetic).

Calibrated threshold R: S .07162662713498312, I .0767089131225481. Also require risk S>=.002; cap27 triggers of first90 (no final30 triggers). Time-only selects ceil(.2*49)=10 time indices after trigger. No test used for calibration.

## Detector / time-slot audit
Calibration 270 probe batches per task (3 seed, first90): log correlation between estimated signed aggregate RMS and actual high/low output discrepancy .999330 (S), .997006 (I). At threshold .01, TP/FP/FN/TN S 127/1/3/139; I 71/0/2/197. Threshold used for training differs from this diagnostic classification threshold.
Independent inputs, confirmation seeds, initial W and ordinary-trained final W, 8 batches each, 256 batches. Per-condition log correlations .9993908–.9998867. Aggregated confusion 148/1/1/106; repeated batches within a seed are not independent seeds.
Fixed-W selective precision: top10/49 time slots versus exactly 10 random slots on the same inputs and weight matrix. Compare normalized output RMS error to fully FP64 trace, report median ratios relative to ordinary baseline:
|task/stage|selected ratio [range]|random ratio [range]|selected < random (batches /64)|seed-level matched wins /8|
|---|---:|---:|---:|---:|
|S initial|.711 [.079,5.573]|.803 [.295,3.870]|43|7|
|S final low|.814 [.225,1.872]|.915 [.380,2.827]|36|6|
|I initial|.712 [.096,2.314]|.873 [.180,4.944]|44|7|
|I final low|.719 [.165,1.892]|.821 [.294,2.091]|41|7|
Seed-level wins use positive median of 1-selected/random over each seed's 8 batches. All medians descriptive. Targeted numerical correction works in many cases but can increase errors when contributions cancel or boundaries change rounding. This is virtual trajectory accuracy, not trained ordinary inference accuracy. No deployment-time mixed precision.

## End-to-end training (primary)
FP16 deployment terminal worst-output NMSE for 8 seeds per cell; first observed validation pass is censored at130 after 120 attempts. All attempts completed. CPU elapsed includes ordinary acceptance, extra precision recalculation, detector and validation; excludes terminal test:
|task|mode|pass/8|NMSE median [range]|first median|time seconds median|
|---|---|---:|---:|---:|---:|
|S|low|3|.599694 [.000684,2.742]|130|2.523|
|S|high first90|4|.473538 [.000283,2.969]|95|1.857|
|S|adapt_update|4|.054677 [.000392,1.374]|105|2.578|
|S|periodic_update|3|.551080 [.000393,1.796]|130|2.346|
|S|adapt_time|3|.578982 [.000598,1.806]|130|2.745|
|S|random_time|4|.214995 [.000184,1.481]|105|2.540|
|I|low|3|.1587 [.000338,.9074]|130|2.444|
|I|high first90|4|.01611 [.000216,.8784]|115|1.820|
|I|adapt_update|3|.2433 [.000401,.9074]|130|2.398|
|I|periodic_update|3|.3813 [.0000912,.9978]|130|2.476|
|I|adapt_time|3|.3859 [.000206,.9074]|130|2.616|
|I|random_time|5|.002671 [.000281,1.005]|95|2.54|
Precise ranges in adaptive_summary.csv; no significant claim. S adapt_update 7/8 paired wins vs low, 6/8 vs equally counted periodic; median paired NMSE reduction vs low 33.426%, not the ~90.9% difference of medians. S adapt_time 4/8 wins vs low, 3/8 vs random, median paired change −0.212%. I adapt_update 4/8 vs low and 4/8 vs periodic (one tie), median paired reduction 4.986%; I adapt_time 2/8 vs low, 3/8 vs random (one tie), median paired reduction −53.99%. All 4 primary algorithm/task combinations FAIL prespecified full criteria (pass count >=7, cost reduction >=30% vs high, paired effect >=20%, matched wins >=6). Individual cases improved; cannot generalize acquisition benefit. FP16 CPU matmul is slow here relative to FP64. Timing not GPU equivalent; recomputation and detector overhead count.

Selected high forward state-sample steps S high control 141120, adapt_update median 42336 (70% reduction), adapt_time median 8640 (93.88% reduction); detector shadow 35280 additional FP64 state-sample steps for either adaptive arm (8 probes ×49×90); plus adjoint/other overhead. High+shadow ratios .55 and .311 respectively vs high control forward count; not actual overall high-precision FLOPs or measured acceleration. Median S adaptive_update wall time 38.8% longer than high control. No CPU speed claim. Supplemental FP32: low and adaptive each 2/5 pass, identical final weight SHA256 for all 5, zero triggers; detector adds ~.10s median (low .450s, adaptive .555s). Numerical precision was not limiting in those cases under threshold. Task optimization itself difficult at horizon49.

## Verification
All 106 confirm/supplement checkpoints verified raw SHA256, independent literal core states with explicit dtype readout scored exactly (max difference 0), independent np.where activation implementation reproduced terminal NMSE exactly 106/106. Literal core.readout promotion differed numerical values (max NMSE absolute difference .000531449) but pass flags matched all 106. All final30 updates ordinary; paired controls exactly match selected high-step counts, random-time control per-attempt counts. Six calibration repeats matched 720 event rows exactly and archive contains initial and final arrays incl calibration and witnesses. FP64 high-only Jacobian check with small contractive W had tiny derivatives, so additionally checked near dense-perturbed constructive witnesses: S max abs 3.677e-8 (34 columns), I 9.383e-9 (42 columns); relative Frobenius differences 3.387e-10,1.540e-10, max derivative norms 84.2,87.9. Surrogate gradient at rounded transitions not exact rounding derivative.
Environment AMD EPYC 9V74, NumPy 2.3.5, OpenBLAS 0.3.30, one BLAS/OMP thread, clock unmeasured, CPU only, matched B32, elapsed entire primary+calibration run 285.455 s (excluding second replay/audits), no paid compute. Outputs and scripts stored on research branch; original architecture and main unchanged.

H: selectively compute high-risk updates/times at higher precision during learning, then deploy ordinary precision. T: 6 fresh calibration, 96 independent FP16 and 10 supplemental FP32 fits under fixed protocol, paired controls and checkpoint audit. D: finite-time error estimation and targeted virtual trajectory correction PASS (descriptive audit with mixed exceptions); acquisition advantage FAIL for full primary criteria; S adaptive update partial support, I not supported; GPU efficiency and causal generalization UNCERTAIN. C: local numerical error contribution is not marginal benefit of higher-precision optimization; corrected trajectories can produce a gradient mismatched to ordinary residual, high ranking ignores cancellation, finite steps and recasts, hard optimization path even FP32. U: 8 seeds per task, repeated diagnostic batches, narrow task family, precision and backend, no independent cross-hardware repeat. 
Next falsifiable variant: keep normal residual for the GN right-hand side but use high/selected virtual Jacobian only where detector flags numerical derivative reliability issues; separately check agreement with finite difference of a smoothed deployment objective; use fresh seeds and equally counted controls. This is a distinct follow-up hypothesis, not tested here.
