# Event-triggered reward optimization (2026-12-14)

ARC recurrence, activation, fixed readout and ordinary BPTT+Adam remain unchanged. Optimize when to invoke expensive reward-time selection. This is an exploratory study under a matched approximate dense MAC budget, not a proof of an optimal reward policy.

## Design

Six policies: known fixed times; reassignment every block; periodic priority2 flow; sparse flow every fourth block; event-triggered cheap reassignment; event-triggered priority2 flow. Event policies use a separate fixed monitor panel (32 examples) and a fresh candidate probe (16 examples). Trigger initially, if incumbent relative improvement is <10%, if an alternative reduces current monitor score >=20%, or after four blocks. Thresholds fixed before training. Block128, flow cutoff 75% of budget, then cheap selection. One direct loss point per teacher. See PLAN.md.

Fresh data seed826421, initial seeds100–103, width28/56/128 planned, H16, 8 teachers, two input variables, FP64, batch32, Adam lr=.001, clip1. Train4096, monitor512, probe512, calibration2048, test2048. Paired initialization and training minibatches. Output times calibrated separately from test labels for every policy. Budget2048 BPTT-equivalent dense MAC units; training, monitor, candidate probe, trace probes and all kernel products charged. Excludes activation, optimizer and selection algebra overhead; not exact runtime matching.

48/72 planned runs completed: width28 and56, all six policies, four seeds. Width128 execution timed out before any complete run was logged; no results imputed. An initial streaming session launch was unsupported; synchronous batches completed. A pandas column-name collision in an intermediate summary was corrected in final verification. Training policies were not changed after results.

## Results

J = mean plus maximum teacher NMSE. All-hit = all eight absolute errors <= .025. Strict success requires all teacher NMSE <= .001: 0/48 including fixed. Four-seed medians; kernel products are sums.

| Width | Method | J | All-hit | Products |
|---:|---|---:|---:|---:|
|28|fixed|.010068|.788086|0|
|28|reassign|.181093|.199463|0|
|28|periodic|.180461|.187744|2492|
|28|sparse|.253168|.158691|900|
|28|event_cheap|.163181|.214844|0|
|28|event_flow|.178726|.192139|1572|
|56|fixed|.003453|.959229|0|
|56|reassign|.008258|.892334|0|
|56|periodic|.009409|.907715|2652|
|56|sparse|.003903|.962158|934|
|56|event_cheap|.007003|.905518|0|
|56|event_flow|.005767|.941650|1144|

Both completed widths pass the descriptive predeclared gate versus periodic flow: median J ratios .990390 and .612918; product ratios .630819 and .431373. Total products 2716 vs 5144 (47.20% reduction). Event flow beats periodic in 3/4 pairs at each width, but known-time fixed in only 1/4 at each. Sparse flow beats event_flow in J on all four width56 seeds while using fewer products. At width28, event_cheap has a lower median J than event_flow, although event_flow wins 3/4 individual pairs. No statistical noninferiority, robust scaling advantage or universal optimum established.

## Verification and reproduction

Independent forward/metric verification: 48 models, 196608 calibration/test input-model pairs, maximum NMSE discrepancy 2.776e-16. Zero calibration objective gap, all-hit discrepancies, success mismatch, cost-log error, budget violations and exact split overlap. Eight paired initial conditions match exactly. Not independent training replay.

AMD EPYC 9V74, Python3.13.5, NumPy2.3.5, SciPy1.17.0, pandas2.2.3, OpenBLAS0.3.30 one thread, four concurrent workers, clock unmeasured. Recorded elapsed times are not controlled wall-clock benchmarks. Repeated monitor panel reuse is a possible source of overfitting. This study scales width only; input dimension remains two.

The complete local research bundle ARC_REWARD_TRIGGER_20261214.zip contains the exact training script and dependencies, all logs, checkpoints, verification code, and SHA-256 manifest (67 checked files). Archive SHA-256: 9699ce69becb57e6cd54d68ccb243e84736b3c7fc7bcdca07fc763007a986819. It is not hosted as a repository download. In the bundle run python -m pip install -r requirements.txt; python trigger.py --width 28 56 --seeds 100 101 102 103 --workers 4; python verify.py. Use a fresh copy without prior run logs and checkpoints to rerun. Completed jobs in existing logs are skipped. The repository publishes aggregate results and the extracted event rule; the exact complete execution environment is in the archive.

## Next

Compare different reward commitment lengths and selection costs at matched total compute. A costly selection must compensate for training updates foregone. Measure durable held-out improvement per unit of compute, include sparse and cheap baselines, and use fresh seeds/splits. The current trigger thresholds are a heuristic rather than an optimal stopping rule. No architecture additions or internal circuit supervision.

The public summary.csv is a rounded selected-column export; use the full archive for unrounded values and per-run timings.
