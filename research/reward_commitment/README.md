# Reward commitment and first-step feasibility (2026-12-14)

ARC architecture, activation, fixed scalar IO, synchronous recurrence and BPTT+Adam are unchanged. Two independent exploratory stages: 72 commitment runs and 24 screening follow-up runs. All 96 completed. The original archive ARC_REWARD_COMMITMENT_20261214.zip (11,191,499 bytes) has SHA-256 647af58089409f92758a58611557808de559677fa1fe3ca47d6057538a6b3bb2. It includes the full scripts, two plans, all weights, histories, and verification. Not hosted as a repository download. CSVs here are rounded selected-column exports.

## Commitment model

All quantities dimensionless. Suppose an assigned monitor loss during a commitment of l updates is J(l)=J_inf+A exp(-k*l), A,k>0. Charge setup c>0 in update-equivalent units. Average improvement per cost R(l)=A(1-exp(-k*l))/(l+c). Its derivative has the sign of exp(-k*l)(1+k*(l+c))-1. The latter decreases strictly from k*c>0 to -1 (derivative -k^2*(l+c)*exp(-k*l)). Thus the unique positive optimum obeys exp(k*l)=1+k*(l+c). This is an exact optimum of an assumed exponential improvement curve, not a global optimum of nonlinear learning or a causal continuation decision after the setup cost is sunk. No value of switching is modeled.

Given measurements J0,J1,J2 at 0,64,128 updates with the same reward assignment, estimate k=-log((J1-J2)/(J0-J1))/64 if both improvements exceed 1e-12 and the second is smaller. Pick total duration L in {128,256,512,1024} maximizing (1-exp(-k*L))/(L+c), including actual selection and three monitor forwards in c. Increasing improvement chooses 512; invalid fit 128. Fall back to the remaining budget if a fit is unaffordable.

## Commitment experiment

Fresh data seed826422, paired initialization seeds104–106, N28/56/128, H16, K8, two input variables, FP64, batch32, probe16, monitor32, Adam lr=.001, clip1. Train4096, monitor512 (fixed panel of32), probe512, calibration2048, test2048. All policies get 2048 update-equivalent dense MAC budget, accounting for training, monitor/probe, trace JVPs and kernel products. Selection algebra and optimizer/activation overhead excluded. Flow uses previous priority2 three-candidate evaluator, eight trace probes, 32-product cap/candidate, tolerance .001; flow allowed before 75% of budget if reserve sufficient. Unknown-time candidates do not use test labels. All test times are calibrated on a separate split. J=mean+max teacher NMSE, all-hit all eight absolute errors<=.025, strict success every teacher NMSE<=.001.

Median J:
|N|Fixed|Cheap128|Cheap512|Cheap once|Flow128|Flow512|Flow1024|Flow fit|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|28|.008832|.135588|.151635|.063680|.127859|.098573|.090254|.143163|
|56|.004155|.171124|.348950|.185239|.177712|.078472|.370360|.183843|
|128|.010520|.005418|.009985|.492394|.015499|.012626|.009937|.011881|

All 72 runs fail the strict success threshold. Cheap128 at width128 beats known-time fixed on all three paired seeds; median J reduces by 48.5%, all-hit90.33% vs77.29%. Not a monotonic width effect. Flow_fit fails the predeclared gate at every width (median J <=1.10*flow512 and kernel calls <=flow512); J ratios 1.452/2.343/.941, product ratios 2.177/2.669/2.434. Of 79 fit decisions, all 33 valid exponential fits and 34 invalid fits choose L128; 12 increasing-progress fallbacks choose L512. The observed adaptive policy mostly returns to frequent selection. No statistical superiority claim.

## Necessary condition for first-step rewards

Assume separate raw input/readout coordinates, no constant or bias, all other initial states zero, phi(0)=0, phi'(0)=1. Let u,v be the two readout neurons' input coefficient vectors. The first output is o1(x)=(phi(u^T x)-phi(v^T x))/sqrt(2), with gradient at origin (u-v)/sqrt(2). If a nonzero target has zero gradient at origin and must be reproduced exactly on an open neighborhood, equality implies u=v, so o1 is identically zero, a contradiction. Width-independent necessary condition, not a lower bound on finite-sample approximation error or a sufficiency result for later steps.

At N56, 19/21 unknown-time commitment runs have a cubic worst teacher. Across unknown-time commitment runs, 9 nonlinear targets remained assigned at step1 in the final training block; their median calibrated test NMSE .434100. Calibration may select a different time. Association, not causation.

## Fresh feasibility-screen pilot

Follow-up specified after commitment observations. Fit complete degree<=3 polynomial basis (including constant) on training samples only. If relative fit residual<1e-10, constant/linear coefficient norm<=1e-10*max(1,coefficient norm), target norm>1e-12, exclude first time for that teacher during reward assignment. It automatically identifies teachers2,3,4,5,6,8 here. The theorem applies to the known polynomial targets; in general a finite-data fit is heuristic. Delay-all control masks first time for all teachers. No masking at calibration or testing. New split seed826423, seeds107–109, widths56/128, four policies, same budget/optimizer, both BLAS libraries explicitly one thread. Screening algebra is outside MAC proxy.

|N|Policy|Median J|All-hit|
|---:|---|---:|---:|
|56|fixed|.005744|94.73%|
|56|cheap128|.520388|25.83%|
|56|screen128|.027624|50.20%|
|56|delay128|.027624|50.20%|
|128|fixed|.021861|54.83%|
|128|cheap128|.007159|95.02%|
|128|screen128|.012344|78.66%|
|128|delay128|.007159|90.14%|

Screen gate: median J<=.8*cheap128 and >=2/3 paired wins. PASS N56 (ratio.053084, 2/3 wins), FAIL N128 (ratio1.72435, 1/3 wins). At N56 delay-all gives identical weights/results for all three paired seeds, so the selective criterion is not established as the cause of improvement. Cheap128 at N128 again improves median J vs fixed on fresh split (2/3 wins). No strict successes in 24 runs. Task-specific polynomial diagnostic is not a universal reward solution.

## Verification and limits

96 models, 393216 independent calibration/test forward/metric checks, NMSE max discrepancy2.220446049250313e-16, zero all-hit discrepancies, calibration objective gap, budget error, success mismatch, exact split overlap. 15 paired initializations exactly equal, 79 fit and 294 mask/control assignment checks. The saved architecture/flow dependency files match previous versions byte-for-byte. 121 archived files match SHA-256 manifest. Independent forward evaluation, not independent training replay.

AMD EPYC9V74, Python3.13.5, NumPy2.3.5, SciPy1.17.0, pandas2.2.3, FP64, B32/PB16, four workers, effective clock unmeasured. Initial streaming launch unsupported, then synchronous batches. Width128 first batch timed out without completed records. At smaller commitment widths env requested BLAS1 but measured process NumPy5/SciPy1. Explicit threadpool limits1 recovered width128 and were used for all screening. Do not compare elapsed time across widths. All results are small exploratory pilots, n=3 per cell, no inferential significance. Width scaling with fixed two raw inputs, no NLP or causal circuit reuse validation.

Next: prioritize inexpensive batch-common reassignment and failure recovery. Study feasible reward times and escape from stationary traps independently of duration. General solution must not depend on knowing polynomial form. Compare matched compute across new input sizes and tasks. Expensive surrogate must justify its cost by actual durable function acquisition. Architecture unchanged.
