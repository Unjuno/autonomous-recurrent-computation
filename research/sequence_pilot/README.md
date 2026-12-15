# ARC: ordered contiguous sequence pilot

This diagnostic corrects the previous emphasis on unordered teacher-time assignment. The core is byte-identical to the reference Git blob `59673f86e16f2851816a0dbfe52aca6e4d9f81dd`. Input tokens are fixed scalar codes, placed in the initial state once. The fixed scalar readout is used at every update. No previously decoded token or target is fed into the recurrence. The only change is the supervision schedule and dataset: an ordered contiguous sequence, not independent unordered teacher slots. Nearest-code decoding is fixed, non-trainable external evaluation.

## Results (3 seeds per cell, whole-sequence exact-match median)

| Task | Width | Start 1 | Start 3 | Adaptive common start 1..3 |
|---|---:|---:|---:|---:|
| Reverse six symbols | 28 | 100% | 100% | 100% |
| Reverse six symbols | 56 | 100% | 100% | 100% |
| Miniature grammar | 28 | 10.00% | 15.00% | 15.00% |
| Miniature grammar | 56 | 11.67% | 26.67% | 21.67% |

The reverse task is exact on all 2048 held-out strings in each of 18 runs; this is not novel-length or natural-language generalization. The miniature grammar task has 60 held-out surface sentences per run. Across all 18 grammar runs, the average position accuracies are 18.796296% (recipient), 99.629630% (has), and 100.000000% (item); the last two positions each have a median of 100% within every width/policy cell but are not universally perfect across all individual runs. The recipient is the limiting output. Verify position accuracies in runs.csv. Best observed grammar result is 51.67% exact match (width56, start3, seed203). The conditional selection of a recipient and the scalar MSE encoding may be factors; the experiment does not identify their causal contributions. A delayed start is an explicit diagnostic, not a requirement of ARC. No output gaps within the supervised sequence, no token reordering. No target-assisted inference: the fixed or final training-selected start is used unchanged on the test set.

The grammar split separates exact surface sentences; equivalent events in different surface forms can cross splits. All names/items are seen in training; input/output code values are arbitrary and the tasks are synthetic. No claims of general NLP, free stopping, variable sequence length, or superiority to conventional models. The extra two steps in the horizon are computed for all policies to match the MAC proxy; earlier outputs before a delayed supervised start are not interpreted as emitted language in that diagnostic.

## Reproduce

In a fresh copy of this directory install numpy and threadpoolctl. `python run.py` runs all 36 paired experiments (existing JSON records skip runs); `python verify.py` replays the saved forward pass independently. Data and initial weights are deterministic from seeds in PLAN.md. `runs.csv` contains individual outcomes, `summary.csv` the median/min/max tables, `models/` the weights and training start-selection histories, `examples.json` example predictions, and `verification.json` verification results. Each of 36 models was re-evaluated, including 18*2048+18*60 = 37944 test input-model pairs. No exact input overlap or compute-budget violation was found. This is forward replay, not independent training replication.

CPU AMD EPYC 9V74 (container 4-CPU quota), FP64, NumPy 2.3.5, batch32, BLAS limited to one thread per worker, four workers, effective clock unmeasured, 2000 update-equivalent MAC budget (fixed 2000 updates; adaptive 1994 with 16 probes, 1999.333 equivalent). The proxy excludes activation, optimizer and selection arithmetic; no elapsed-time benchmark is claimed. First streaming execution attempt was unsupported and did not launch; all jobs completed in synchronous batches. No new architecture, reward meta-optimizer or scaling claim from this pilot.
