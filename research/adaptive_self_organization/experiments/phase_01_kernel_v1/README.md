# ARC-AOS Phase 1 kernel v1 (K1) — preregistered implementation confirmation

Status: **COMPLETE — full three-stage protocol PASS under the separately
preregistered K1 implementation.** Exploration gate PASS (2/12 eligible cells,
selected N56 nonpolynomial); fresh 8-seed confirmation PASS; fresh 20-seed major
confirmation PASS. Independent final verifier v3 passed 20/20 checks. New
learning attempts: **320** (180 exploration + 40 confirmation + 100 major);
cumulative ARC-AOS ledger **500/2000**.

This version is separate from Phase 1 v1. It does **not** change or rescue the
v1 result (exploration FAIL, 0/12 eligible cells, confirmation/major NOT_RUN) or
the diagnostic-v1 verdict (`FUNCTION_EVALUATION_DOMINATED`). Results are
implementation-specific and limited to the frozen finite synthetic tasks,
seeds, selected cell and measured per-process CPU on one machine/backend. They do
not establish circuit sharing, hardware-independent efficiency, Phase 2
authorization or superiority over other architectures.

Preregistration: [`../../preregistration/PHASE1_KERNEL_V1.md`](../../preregistration/PHASE1_KERNEL_V1.md);
config: [`../../configs/phase1_kernel_v1.json`](../../configs/phase1_kernel_v1.json);
pre-run freeze: [`kernel_manifest.json`](kernel_manifest.json);
full result report: [`../../reports/PHASE1_KERNEL_V1_RESULTS.md`](../../reports/PHASE1_KERNEL_V1_RESULTS.md).

## What changed and what was held fixed

The only scientific change relative to Phase 1 v1 is the evaluation/backward
implementation of the adaptive anchored compact cubic spline correction for
A1/A2/A3: K1 (`../../src/model_kernel_v1.py`) evaluates the mathematically
identical piecewise cubic on its local 12 half-unit intervals with gathers and
`bincount` adjoints instead of dense basis evaluation. A0/A4 use unchanged
`arc/core.py`; fixed 32-row diagnostics use unchanged dense `src/model.py`.
Methods, widths, task families, targets, optimizer, update cap, checks, gate,
censoring, paired-ratio rule and decision thresholds are unchanged from v1.

Fresh datasets and model seeds disjoint from v1 were frozen before launch:
data seeds `2026122100`/`2026122200`/`2026122300`, model seeds
`2026122101..2103`/`2026122201..2208`/`2026122301..2320`. Dataset raw SHA256:
explore `a40f1e3a2c95e6b0a421f1d333f69ffc07ab9e403da8668dfac318fa368ca729`,
confirm `350ab72e9625262b86a196893d19f2d9defb93005a1b5cfc839e58bdec795a48`,
major `d0f9f652ce1255960998745debfa8f3ecdfd75ca8c8ad76842b0bce7f9426cca`.

Pre-run equivalence on 108 frozen v1 adaptive final checkpoints passed the
predeclared `1e-12` tolerance: max forward `2.1788e-15`, loss `8.066e-17`,
grad_w `6.675e-15`, grad_c `1.109e-14`; tails outside `|z|>=3` exactly zero
correction. The separate engineering microbenchmark (zero new learning) is
context only, not a gate outcome.

## Frozen results

### Exploration (180 runs, 3 workers, all `ok`, 4,860 checkpoints)

- Eligible cells: **2/12** (N28 nonpolynomial and N56 nonpolynomial). Selected
  cell by the frozen ranking: **N56 nonpolynomial** (worst-of-two median paired
  upper bound 0.588 vs 0.667 for N28 nonpolynomial).
- Selected cell: A2 hit and passed validation/test 3/3; A0/A4 administratively
  censored 3/3 each (median gate-update lower bound 6,000); A2 certified cheaper
  3/3 vs each baseline; median paired upper bound 0.588 vs A0, 0.529 vs A4.
- Across all 36 runs/method: A2 hit 35/36, final validation/test pass 35/36; A1
  34/33/33; A0/A3/A4 27/27/27. All 180 runs `ok`. 10 runs passed the gate at
  some checkpoint and later left it (`lost_gate_after_hit`); final outcomes are
  preserved per run.

### Fresh 8-seed confirmation (40 runs, 1 worker, all `ok`, 1,080 checkpoints)

- Selected cell N56 nonpolynomial: A2 final test 8/8; A1 7/8; A0/A3/A4 0/8.
- A2 vs A0: 7/8 certified cheaper pairs, median paired upper bound **0.570**.
- A2 vs A4: 7/8 certified cheaper pairs, median paired upper bound **0.517**.
- Seed 2026122204 was the single A2 seed above baseline full-run CPU (ratio
  1.861 vs A0, 1.767 vs A4); all predeclared conditions still passed.

### Fresh 20-seed major confirmation (100 runs, 1 worker, all `ok`, 2,700 checkpoints)

- Selected cell N56 nonpolynomial: A2 final test **20/20**; A1 20/20; A0/A3/A4
  0/20 (all administratively censored at 6,000 updates).
- A2 vs A0: **20/20** certified cheaper pairs, median paired upper bound
  **0.575** (range 0.428–0.893).
- A2 vs A4: **20/20** certified cheaper pairs, median paired upper bound
  **0.555** (range 0.403–0.800).
- A2 median first-hit update 1,750 (range 1,250–2,750), median first-hit CPU
  2.086 s. Baseline median full-6,000 CPU: A0 3.633 s, A4 3.883 s. A1 median
  first-hit update 3,125 (range 2,250–5,750), median first-hit CPU 3.688 s.
- **Limitation retained:** A2 full-6,000-update CPU median was 7.008 s
  (~1.9x baseline full-run CPU) because spline evaluation still costs more per
  update. The passing claim is lower acquisition CPU to the validation gate, not
  lower total training cost at equal updates. Ten runs left the gate after an
  earlier hit (A1 8, A2 2) but all finished above final validation/test gate.

## Verification and preserved failures

The frozen v1 verifier is unchanged and its hash still matches the manifest. Its
post-run FAIL was verifier-only: it read a nonexistent diagnostic field
`verdict` instead of the actual `diagnostic_verdict`. Preserved in
[`verification_v1_fail.json`](verification_v1_fail.json) /
[`verification_v1_fail.csv`](verification_v1_fail.csv); independent v2 fixed
that field name (12/13 -> 13/13 at exploration, after which confirmation
proceeded under the frozen rules).

After confirmation, verifier v2 failed only because its recomputed paired
decision dictionaries omitted the published `raw_ratio` key; preserved in
[`verification_v2_fail.json`](verification_v2_fail.json) /
[`verification_v2_fail.csv`](verification_v2_fail.csv). Verifier v3 adds that
key with no change to values, thresholds or decisions. Final
[`verification.json`](verification.json) /
[`verification.csv`](verification.csv): **PASS 20/20**, including manifest
hashes, frozen dataset regeneration, fresh-seed disjointness, prior
v1/diagnostic invariance, all 320 run records and 8,640 checkpoint replays,
kernel equivalence on new checkpoints, independent exploration/confirmation/
major decision recomputation, archive manifest integrity (8,966 files) and
ledger 180+320=500/2000.

## Published artifacts

- [`kernel_manifest.json`](kernel_manifest.json): pre-run frozen hashes (23 text
  files, 3 datasets, 3 pre-run aux files); unmodified since commit `86a4104`.
- [`explore_runner.log`](explore_runner.log), [`runs.csv`](runs.csv),
  [`histories.csv`](histories.csv), [`explore_analysis.json`](explore_analysis.json),
  [`explore_selection.json`](explore_selection.json): exploration records.
- [`confirm_runner.log`](confirm_runner.log), [`confirm_runs.csv`](confirm_runs.csv),
  [`confirm_histories.csv`](confirm_histories.csv),
  [`confirm_analysis.json`](confirm_analysis.json): confirmation records.
- [`major_runner.log`](major_runner.log), [`major_runs.csv`](major_runs.csv),
  [`major_histories.csv`](major_histories.csv),
  [`major_analysis.json`](major_analysis.json): major confirmation records.
- [`equivalence.json`](equivalence.json), [`benchmark.csv`](benchmark.csv),
  [`benchmark.json`](benchmark.json): pre-run equivalence and zero-new-learning
  engineering benchmark.
- [`verification.json`](verification.json), [`verification.csv`](verification.csv):
  final verifier v3 PASS 20/20; prior verifier-fail artifacts preserved as above.
- [`archive_manifest.csv`](archive_manifest.csv): path, bytes and raw SHA256 for
  all 8,966 files in external archive `~/ARC_Library/ARC_AOS_phase1_kernel_v1`
  (473,953,185 bytes: 3 frozen datasets, 320 run JSON records, 8,640 `.npz`
  checkpoints, 3 environment JSON files). Full checkpoints remain external.

Totals: kernel-v1 full-run process CPU sum 1,547.97 s (759.14 explore + 227.28
confirm + 561.55 major), sum per-run wall 1,591.28 s; elapsed wall 261.7 s
(explore, 3 workers), 233.2 s (confirm, 1 worker), 576.3 s (major, 1 worker).

## Reproducibility commands

From the repository root `C:\Users\junny\ARC`:

```powershell
python research\adaptive_self_organization\src\phase1_kernel_analyze.py --stage explore
python research\adaptive_self_organization\src\phase1_kernel_analyze.py --stage confirm
python research\adaptive_self_organization\src\phase1_kernel_analyze.py --stage major
python research\adaptive_self_organization\src\phase1_kernel_verify_v3.py
```

Do not rerun training into the existing archive unless intentionally reproducing
in a new archive. Frozen source files listed in `kernel_manifest.json` must not
be edited.

## Continuation boundary

The preregistered kernel-v1 protocol ends here. Its PASS is implementation- and
cell-specific and does **not** automatically authorize Phase 2 or any
circuit-sharing claim. Any next phase or new method must be separately
preregistered with its own frozen plan, config, run counter and independent
verification before training.
