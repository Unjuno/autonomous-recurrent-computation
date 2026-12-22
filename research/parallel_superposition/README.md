# ARC parallel superposition
Start with [results](RESULTS.md), [theory](THEORY.md), [audit](AUDIT.md), [ledger](HYPOTHESIS_LEDGER.md), [GPU status](GPU.md). Original [PLAN](PLAN.md) preserved. A, B and C were frozen in commits eb78fd4, f03d9ce and e72eaaa. No change to arc/core.py.

## Reproduce
Use a clean checkout, Linux x86_64 CPython 3.12, working directory research/parallel_superposition. Outputs overwrite local CSVs, use a disposable copy.

```sh
python -m pip install --require-hashes -r cpu.lock
python smoke.py raw/smoke
python smoke.py raw/smoke
python math_check.py
python runner.py
python transfer.py
python curvature.py
python io_test.py
python check_extra.py
python stats.py
```

For local CUDA 12 install gpu.lock with --require-hashes in a separate environment and run python smoke.py raw/cuda --cuda. Never reuse a CPU checkpoint directory for GPU evidence. GPU Control uses the root manifest. Check device, tensor placement, pool allocation, runtime and numerical errors before accepting results.

runs.csv task 1–5 in results table order. first_val −1 means never observed by attempt 120. transfer.csv first 85 means censored, not 85 real attempts. curvature.csv counts proposals including rejections. effects.csv columns 2 and 3 denote output times. io.csv start is internal time. Failures are retained inline with successes. Weights regenerated under raw, SHA-256 over contiguous FP64 array bytes, not NPY headers. NPZ smoke digest covers the file. No bulk weights uploaded. verify.py independently scores A, checks analytic controls and rebuilds effects. check_extra.py also checks B and C. Cross-platform hashes may differ. Timing columns are descriptive logs only.

[Failure index](failures.csv) covers terminal quality failures including IO diagnostics. The two CSVs with intervention and IO rows are diagnostics on trained weights, not extra training runs.

Run python transplant.py after runner.py for [D](D.md). It imports verify.py and also regenerates effects.csv. [transplant.csv](transplant.csv) includes its own failures. The original failure index predates D.
