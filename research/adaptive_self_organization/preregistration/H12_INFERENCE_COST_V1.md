# H12/R13 inference-cost v1 — zero-learning preregistration

Status: fixed before running the final inference-cost measurement. Date
2026-12-16 Asia/Tokyo. Authority: the re-shared source priority list places
H12 second; this study is **zero new learning**. It creates no task-learning
attempts and does not change the ARC-AOS ledger (currently 1,244/2000).

## Question

The source H12/R13 documents propose tolerating training cost to maximize
inference efficiency and ask how much inference resources can be reduced by
fixing/compressing learned activations. Using **existing frozen kernel-v1
checkpoints**, does the per-neuron adaptive K1 model (A2) have lower measured
inference cost than the fixed-activation or shared-correction ARC controls at
the previously selected cell, and how do measured CPU/wall time and analytic
dense MACs scale with width?

This is not a training study and not a Transformer comparison (no Transformer
model exists in the repository). It measures forward inference of the frozen
ARC methods only.

## Frozen inputs

- External archive `~/ARC_Library/ARC_AOS_phase1_kernel_v1`
  (kernel manifest and archive manifest are already frozen; do not edit).
- **Major primary set** (selected cell N56 nonpolynomial, all 5 methods x 20
  fresh seeds = 100 final checkpoints at update 06000):
  run ids `{A0,A1,A2,A3,A4}_N56_nonpolynomial_s2026122301..2320`.
  A0/A1/A2/A3 have width 56; A4 is the matched-width baseline with width 60
  (the same convention as the frozen kernel-v1 records).
- **Exploration width-scaling set** (all 5 methods x widths 14/28/56 x 4
  families x 3 seeds = 180 final checkpoints at update 06000):
  run ids `{A0,A1,A2,A3}_N{w}_{family}_s2026122101..2103` and
  `A4` records with their stored width from the frozen records/config.
- Each checkpoint's raw SHA256 must match the corresponding row of
  `experiments/phase_01_kernel_v1/archive_manifest.csv`; each dataset's raw
  SHA256 must match `kernel_manifest.json`. Test split used: `raw_test` and
  `{family}_test` from the frozen stage dataset (`data/major.npz` or
  `data/explore.npz`), embedded exactly as the runner does
  (`x[:,0]=0.5*raw[:,0]`, `x[:,1]=0.5*raw[:,1]`, other coordinates zero).
- Horizon `T=6` updates; output readout is fixed `(h[12]-h[13])/sqrt(2)`.
  A0/A4 use unchanged `arc/core.py::rollout`; A1/A2/A3 use unchanged
  `src/model_kernel_v1.py::forward` with the checkpoint's `c` rows.

## Frozen measurement protocol

- Single process, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`,
  `MKL_NUM_THREADS=1` set before NumPy import; record Python/NumPy/OS/CPU
  environment in `result.json`. No other heavy job intentionally run during
  measurement.
- Batch: the full frozen test split, B=2048 rows per forward call for every
  run (timing measured on that fixed input; targets are not used for timing).
- For each checkpoint: load `w,c` (allow_pickle=False); warm up one block of
  `inner` calls; then run `R=5` measured blocks, each executing `inner`
  consecutive forward calls. Time each block with `time.process_time()`
  (process CPU) and `time.perf_counter()` (wall). Record every block time.
  Per-call CPU/wall = median over the 5 blocks of block_seconds / `inner`;
  per-example CPU/wall = per-call / B.
- `inner` by width: `N=14 -> 16`, `N=18 -> 16`, `N=28 -> 8`, `N=32 -> 8`,
  `N=56 -> 6`, `N=60 -> 6` (blocks are long enough to exceed Windows CPU tick
  quantization; this was checked only for engineering feasibility before
  freezing, without changing the rule). **Pre-final amendment:** attempt 1
  stopped with `KeyError: 18` before writing any result file because the
  original map omitted the A4 matched exploration widths 18 and 32. The
  failed attempt is preserved as `experiments/h12_inference_cost_v1/attempt1_error.txt`;
  the mapping was extended to those adjacent widths without changing any
  metric, endpoint or decision rule before the final run.
- Quality check: independently recompute final test NMSE from the loaded
  checkpoint and frozen test targets (`invvar` from train targets, ddof=0,
  active columns 1,3,5) and require max absolute difference <= `1e-10` from
  the record's `final_test_nmse`; record the actual max difference. All
  arrivals must be finite.

## Frozen metrics and decision rules

- Per-run: CPU and wall seconds per call and per example (median across
  blocks), analytic dense matrix-vector MACs per example = `T * N^2` with
  `T=6` (activation/readout operations excluded, matching the training MAC
  proxy convention that excludes activation overhead), stored `W` entries
  `N^2`, stored adaptive coefficient entries `rows(c)*8` (`0` for A0/A4,
  `1*8` for A1, `N*8` for A2/A3), total stored entries `N^2 + c_entries`,
  final test pass/mean NMSE from records and recomputed.
- **Primary endpoint (major set)**: paired by seed `s` (common seed ids across
  methods), compute `R_s = cpu_per_example(A2,s) / cpu_per_example(X,s)` for
  `X in {A0, A4, A1}`; report median `R_s`, min/max, and count of seeds with
  `R_s < 1`. Define `A2 cheaper than X` iff median `R_s < 1.0` **and** at
  least 16/20 seeds have `R_s < 1.0`.
- **Primary verdict**:
  - `H12_INFERENCE_EFFICIENCY_SHOWN` iff A2 is cheaper than A0, A4 and A1, and
    A2's final test pass count is at least each comparator's count.
  - Otherwise `H12_INFERENCE_COST_NOT_REDUCED` (with all measured ratios
    reported; no post-hoc category).
- **Width scaling (exploration set)**: for each method, compute median
  per-example CPU time across seeds/families at each width and the log-log
  slope of median CPU per example vs stored width over available widths; also
  report all arm/family medians. Descriptive; no gate beyond reporting finite
  positive timings.
- Pairwise ratios use unrounded CSV values; report to meaningful precision.
- Any timing failure/non-finite output or hash/mismatch is recorded as a
  failure and never dropped. No threshold is changed after seeing outcomes.

## Limits and non-claims

This measures Python/NumPy FP64 CPU forward time on one machine/backend for
the frozen kernel-v1 checkpoints on one fixed batch size. It does not compare
to Transformers or other architectures, does not test equal quality where
baselines fail quality, does not measure GPU/compiled/hardware-independent
speed, and does not verify H12's long-term targets (1/10 parameters, 1/10
MACs, 3x speed). Analytic MACs count only dense `W` multiply-adds; spline
evaluation cost is captured by measured time, not by the analytic MAC number.
No training, no checkpoint modification, no new learning attempts.

## Artifacts

- `src/h12_inference_cost.py` — measurement and aggregation.
- `src/h12_inference_cost_verify.py` — independent replay of hashes, quality
  recomputation, per-seed ratios, scaling tables and verdict.
- `src/h12_manifest.py` — frozen hash manifest after outputs exist.
- `experiments/h12_inference_cost_v1/` — `result.json`, `runs.csv`,
  `analysis.json`, `h12_manifest.json`, `verification.json`, `README.md`.
- `reports/H12_INFERENCE_COST_V1.md` — result report.
