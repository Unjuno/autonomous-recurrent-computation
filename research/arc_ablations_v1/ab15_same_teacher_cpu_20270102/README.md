# AB-15 P0: same-teacher timing isolation (2027-01-02)
Base main aff53c03d6f3f899d3e8fdfcbac74ea5acbe927f. Additive research only; Original architecture blob 86bd92409dd18d08e071e1073a13912695cb499a, no core or prior receipt changes. Issue #1 body is stale (all queued), canonical ABLATION_TASKS and arc_ablations_v1 README show 17/17 pilots, not confirmations. No paid resources.

## Prior receipt audit (no retraining)
Read run_ablations.py (41e5b79ac74483c2c31f7b29ad0806d0a71c2981), arc_ablation_main_runs.csv (fff095f73769fe760978ea5f123d791c256cbe28), VIII-05, LP-15, architecture, II-03, VII-03 and related reward studies. Independently parse test_nmse_per_target in retained CSV:
| Arm | Mean at physical t4 | t8 | t12 | all three <= .01 | t12 <= .01 |
|---|---:|---:|---:|---:|---:|
| baseline | .00023359851 | .00006864732 | .00010346235 | 5/5 | 5/5 |
| terminal | 1.85065531731 | 1.56423809528 | .00004900600 | 0/5 | 5/5 |
| curriculum | .00035245207 | .00025120521 | .00057710723 | 5/5 | 5/5 |
Terminal beats baseline at t12 in 5/5 paired seeds. The prior 0/5 is correct for the joint three-target contract, NOT for terminal acquisition. Terminal arm observes only the third teacher and is evaluated on three different functions. Timing and supervision content/quantity are confounded. The index 11 is physical update 12, not final unroll update 16. Preserve prior receipts. VIII-05 weighted gradient/descent identities apply to supervised differentiable loss, not RL; positive alignment is sufficient locally under the stated bound, not global acquisition. LP-15 requires dense acquisition plus causal and retention/composition tests, not merely held-out error.

## New pilot
H: with identical final teacher, repeated earlier supervision improves final held-out NMSE under fixed training budget; exploratory meaningful effect: median paired ratio repeated/terminal <= .8 and >=4/5 wins. Also report all-time target retention; threshold .01. Not a confirmatory preregistration or a pure matched-information comparison (repeated labels constrain more state-times, though no new target values are given).
T: five new paired seeds 202701020..24, 10 training runs; width32, H12, one shared W, fixed differential output, no bias/gates/reinjection, dense Gaussian initialization, no teacher circuit. Inputs u,v uniform [-.4,.4], common target u^2+v^2; t=4,8,12 physical updates, terminal weights [0,0,1] vs repeated [1/3,1/3,1/3]. Paired data, initialization, batch indexes; 1024/512/512 train/validation/test, batch64, 300 AdamW updates, cosine .003 to .0003, wd .01, clip1. NMSE = mean squared error / train population variance. 1024 params and 12288 recurrent forward MAC per example both arms, same full unroll and updates; backward/loss overhead not separately measured. CPU Intel Xeon Platinum 8573C, Python3.13.5, Torch2.10.0+cpu, NumPy2.3.5, one Torch thread, OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; FP32 training/primary evaluation, FP64 independent NumPy masked-branch forward. Clock unmeasured. No speed claim.
Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py > reproduced.json
Executed source SHA256 401c5056c096fe5c63fc0fde9d452d34fe7cc4ade1b6e2d816d9c7378ba0a0bd. results.json transcribes full per-seed per-time validation/test NMSE and audit discrepancy (not per-example outputs or checkpoint bytes); JSON serialization may differ from stdout. No checkpoint archive; reproducible seeds/config/source. Audit uses independent implementation, not independent person or retraining.

| Arm | median test NMSE at t12 | t12 pass | all-time pass |
|---|---:|---:|---:|
| terminal | .00060804223 | 5/5 | 0/5 |
| repeated | .00110004423 | 5/5 | 5/5 |
Repeated/terminal paired ratios .461766, 7.784122, 2.077631, 2.747060, .207471; median 2.077631, 2/5 wins. Repeated supervision improves early outputs but not consistently final accuracy; exploratory H not supported. Execution PASS 10/10 finite; independent forward discrepancy maximum 8.101803e-7 across 60 val/test NMSE components (absolute, not bitwise); no independent training replay. C: auxiliary constraints can interfere, optimizer/width/task/budget interactions. U: 5 seeds, finite synthetic support, no clock, no gradient alignment trace, no generalization to RL, no confidence claim; confirmatory n/effect and multiple tasks must be frozen before future runs. No new language/GPU experiment.

## AB-01..17 tracking
All are historical paired-seed pilots; no item upgraded to fully confirmed here.
| Priority | IDs | state |
|---|---|---|
| P0 | AB-08 | prior pilot, fixed/learned/multiple ports inconclusive; confirmation pending |
| P0 | AB-15 | prior pilot audited + new same-teacher CPU pilot, final-improvement H not supported; confirmation pending |
| P0 | AB-17 | prior hold-output pilot, selective completion unresolved; source review below |
| P1 | AB-01,02,05,06,09,10 | prior pilots, confirmatory acquisition, time extrapolation and budget comparisons pending |
| P2 | AB-03,04,07,11,12,13,14,16 | prior pilots, confirmatory tests pending; preserve mixed/negative evidence |
AB-17 source review: observer computes full trajectory before selecting stop, so simulated step savings are not measured runtime; zero-based index t=4 corresponds to 5 updates. Learned head always chooses earliest index, and no missed-stop metric or delayed-ready task is retained. Absolute-error threshold .05 is not normalized RMSE. Need delayed-ready and wrong-plateau negative controls, matched constant-stop baseline, causal prefix-only observer, real early execution accounting. No new AB-17 training. AB-08/17 and LP-68..72 (dense learning vs teacher feasibility, locked causal tests, retention/reuse), SC prefix correctness and local subsystem stability remain next high-priority work; check latest main for overlapping evidence before execution. II-03 and VII-03 distinguish local or trajectory-specific stability from blanket contraction, which can erase persistent distinctions. Not a complete theory audit of all 72 documents.
