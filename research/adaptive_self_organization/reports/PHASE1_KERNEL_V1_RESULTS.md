# ARC-AOS Phase 1 kernel v1 (K1) — frozen result report

Date: 2026-12-16 (Asia/Tokyo). Preregistration:
[`../preregistration/PHASE1_KERNEL_V1.md`](../preregistration/PHASE1_KERNEL_V1.md);
config: [`../configs/phase1_kernel_v1.json`](../configs/phase1_kernel_v1.json);
pre-run freeze: [`../experiments/phase_01_kernel_v1/kernel_manifest.json`](../experiments/phase_01_kernel_v1/kernel_manifest.json);
experiment index: [`../experiments/phase_01_kernel_v1/README.md`](../experiments/phase_01_kernel_v1/README.md).

## 1. Verdict

**Kernel-v1 full protocol: PASS at all three frozen stages** — exploration gate
PASS (2/12 eligible cells, selected N56 nonpolynomial), fresh 8-seed confirmation
PASS (8/8 final test, 7/8 cheaper than each baseline, median ratios 0.570/0.517),
fresh 20-seed major confirmation PASS (20/20 final test, 20/20 cheaper than each
baseline, median ratios 0.575/0.555). Independent final verifier v3: **PASS
20/20**. New learning attempts: **320**; cumulative ledger **500/2000**.

This result is **implementation-specific and does not rescue or alter Phase 1
v1** (which remains exploration FAIL, 0/12 eligible cells, confirmation/major
NOT_RUN) **or diagnostic v1** (`FUNCTION_EVALUATION_DOMINATED`). It establishes
only that the separately preregistered local-support K1 implementation met the
predeclared Phase 1 quality and acquisition-cost criteria on fresh data/model
seeds at the selected cell. It does **not** authorize Phase 2, identify a
specialized or shared circuit, show hardware-independent efficiency, or prove
superiority over other architectures.

## 2. Relation to prior negative results

Phase 1 v1 failed its cost gate because the adaptive spline's dense basis
evaluation dominated CPU despite real update-count savings (A2 36/36 quality,
0/36 certified cheaper pairs, median full CPU 7.94x A0 / 7.33x A4).
Diagnostic v1 (zero new learning) localized the overhead to function
evaluation. Kernel v1 asked whether the mathematically identical anchored
compact spline evaluated via its local 12-interval piecewise-cubic kernel (gather
+ `bincount` adjoints), with A0/A4 unchanged, passes the identical quality/cost
gates on fresh seeds.

Pre-run equivalence on the frozen v1 archive passed at the predeclared `1e-12`
tolerance over all 108 adaptive final checkpoints: max forward `2.1788e-15`,
loss `8.066e-17`, grad_w `6.675e-15`, grad_c `1.109e-14`, full-validation
forward subset max `2.581e-15`, basis value/derivative diffs ≤ `1.05e-15`, and
exact zero correction/derivative outside `|z|>=3` (also verified at `±1e3`
inputs). Pre-run engineering benchmark (zero new learning; context only, not an
outcome): median kernel step ratio vs baseline 2.533x/2.474x/2.580x at
N14/N28/N56, versus dense-basis 5.078x/6.775x/9.439x.

## 3. Frozen protocol executed

- K1 implementation only change (`src/model_kernel_v1.py`); methods A0–A4,
  widths 14/28/56, A4 matched widths 18/32/60, families polynomial/
  nonpolynomial/recurrent/mixed, horizon 6, outputs at steps 2/4/6, target
  formulas, dense fixed-probe diagnostics, 6000-update cap, batch 32, Adam lr
  0.001 (0.9/0.999/1e-8), joint gradient-norm clip 1.0, 2048/512/2048 rows,
  FP64 NumPy CPU with one BLAS thread per worker.
- Fresh seeds disjoint from v1: data `2026122100`/`2026122200`/`2026122300`,
  model seeds `2026122101..2103`/`2026122201..2208`/`2026122301..2320`.
- Gate: all active output validation NMSE ≤ 0.01 at any scheduled check; no
  early stop; final test only at update 6000. Primary cost: per-process CPU from
  before per-run data load/init through first gate checkpoint including
  diagnostics/serialization; final test excluded. Comparators administratively
  censored at 6000 contribute conservative upper-bound ratios `c_A2 / d_baseline`.
- Exploration 3 workers (180 runs); confirmation/major 1 worker (40/100 runs).
  Confirmation/major launched only after the preceding frozen gate passed.

## 4. Exploration results (180 runs, 4,860 checkpoints)

All 180 runs completed `ok` (0 numerical/infrastructure failures). 150 runs hit
the gate at some checkpoint; 149 finished passing final validation/test; 10
runs that hit later left the gate (recorded per run as `lost_gate_after_hit`).

| Method | Runs ok | First hit | Final val pass | Final test pass | Admin-censored | Full-CPU median (s) |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 36 | 27 | 27 | 27 | 9 | 2.383 |
| A1 | 36 | 34 | 33 | 33 | 2 | 4.914 |
| A2 | 36 | 35 | 35 | 35 | 1 | 4.922 |
| A3 | 36 | 27 | 27 | 27 | 9 | 4.477 |
| A4 | 36 | 27 | 27 | 27 | 9 | 2.609 |

All 12 width-family cells with frozen selection fields:

| Cell | A2 hit / val pass | Baseline median update LB (A0/A4) | Censored (A0/A4) | Median paired UB vs A0 | vs A4 | Certified cheaper pairs (A0/A4) | Eligible |
|---|---:|---:|---:|---:|---:|---:|---|
| N14 polynomial | 3/3 / 3/3 | 2250 / 2250 | 0 / 0 | 1.341 | 1.100 | 0 / 1 | FAIL |
| N14 nonpolynomial | 2/3 / 2/3 | 6000 / 6000 | 3 / 3 | 0.772 | 0.710 | 2 / 2 | FAIL |
| N14 recurrent | 3/3 / 3/3 | 250 / 250 | 0 / 0 | 1.444 | 1.500 | 0 / 0 | FAIL |
| N14 mixed | 3/3 / 3/3 | 2750 / 2250 | 0 / 0 | 0.833 | 0.833 | 2 / 3 | FAIL |
| N28 polynomial | 3/3 / 3/3 | 1750 / 1750 | 0 / 0 | 0.977 | 0.867 | 2 / 2 | FAIL |
| N28 nonpolynomial | 3/3 / 3/3 | 6000 / 6000 | 3 / 3 | 0.663 | 0.667 | 3 / 3 | PASS |
| N28 recurrent | 3/3 / 3/3 | 250 / 100 | 0 / 0 | 1.500 | 1.600 | 1 / 1 | FAIL |
| N28 mixed | 3/3 / 3/3 | 2000 / 1750 | 0 / 0 | 1.519 | 1.640 | 1 / 0 | FAIL |
| N56 polynomial | 3/3 / 3/3 | 1750 / 2000 | 0 / 0 | 1.186 | 0.847 | 1 / 2 | FAIL |
| N56 nonpolynomial | 3/3 / 3/3 | 6000 / 6000 | 3 / 3 | 0.588 | 0.529 | 3 / 3 | **PASS** |
| N56 recurrent | 3/3 / 3/3 | 250 / 100 | 0 / 0 | 1.125 | 1.300 | 1 / 1 | FAIL |
| N56 mixed | 3/3 / 3/3 | 1750 / 2000 | 0 / 0 | 1.435 | 1.318 | 1 / 1 | FAIL |

Frozen ranking selected **N56 nonpolynomial**: both nonpolynomial cells tied on
censor count and baseline update lower bound; N56 had the smaller worst-of-two
median paired upper bound (0.588 vs 0.667). Other cells failed quality or cost
criteria; nonpolynomial hard-task censoring drove both eligible cells.

## 5. Fresh confirmation results

### 8-seed confirmation (40 runs, 1,080 checkpoints, all `ok`)

Selected cell N56 nonpolynomial: A2 final val/test 8/8; A1 7/8; A0/A3/A4 0/8
(all censored at 6000). A2 had two post-hit gate excursions but final 8/8 pass.

- A2 vs A0: 7/8 certified cheaper, median upper bound **0.570** (range
  0.415–1.861; seed 2026122204 failed).
- A2 vs A4: 7/8 certified cheaper, median upper bound **0.517** (range
  0.372–1.767; seed 2026122204 failed).
- All frozen conditions passed (needed ≥7/8 quality, ≥6/8 wins each, median
  ≤0.70 each).

### 20-seed major confirmation (100 runs, 2,700 checkpoints, all `ok`)

Selected cell N56 nonpolynomial: A2 final val/test **20/20**; A1 20/20; A0/A3/A4
0/20 (all censored at 6000).

| Method | Runs ok | First hit | Final val | Final test | Admin-censored | First-hit CPU median (s) | Full-CPU median (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 | 20 | 0 | 0 | 0 | 20 | — | 3.633 |
| A1 | 20 | 20 | 20 | 20 | 0 | 3.688 | 7.188 |
| A2 | 20 | 20 | 20 | 20 | 0 | 2.086 | 7.008 |
| A3 | 20 | 0 | 0 | 0 | 20 | — | 6.336 |
| A4 | 20 | 0 | 0 | 0 | 20 | — | 3.883 |

- A2 vs A0: **20/20** certified cheaper pairs, median paired upper bound
  **0.575** (range 0.428–0.893).
- A2 vs A4: **20/20** certified cheaper pairs, median paired upper bound
  **0.555** (range 0.403–0.800).
- A2 median first-hit update 1,750 (range 1,250–2,750); all 20 pairs are
  conservative upper bounds `A2 first-hit CPU / baseline full-6000 CPU` because
  every baseline was administratively censored.
- A1 also reached 20/20 final test but with longer acquisition: median first-hit
  update 3,125 vs A2 1,750 and 8 runs with post-hit gate excursions vs A2 2.
- All frozen conditions passed (needed ≥18/20 quality, ≥16/20 wins each, median
  ≤0.70 each).

## 6. Cost interpretation and limits

- **Passing claim is acquisition cost only:** per-process CPU to first reach the
  validation gate (including checks/checkpointing) was 42–58% lower in median
  bound than full 6000-update baseline CPU, under the frozen censoring rule.
- **Not total training cost:** because baselines train all 6000 updates and A2
  was also run to 6000, A2's median full-run CPU (7.008 s) is still ~1.9x A0
  (3.633 s) and ~1.8x A4 (3.883 s). Per-update spline overhead remains.
- **Single cell/families:** only nonpolynomial cells were eligible; selected
  N56 nonpolynomial. Other families/widths did not pass the exploration cost
  gate. No claim spans arbitrary tasks.
- **Finite scope and hardware:** 3/8/20 fresh seeds, synthetic bounded tasks,
  shared stage datasets, one Windows CPU/NumPy/OpenBLAS backend, one BLAS
  thread per worker, per-process CPU timing (concurrent wall time is not an
  isolated benchmark). Results are implementation- and backend-specific.
- **Post-hit excursions:** 10 exploration runs, 4 confirmation runs (A1 2, A2 2),
  and 10 major runs (A1 8, A2 2) passed the gate at some checkpoint and later
  left it; final outcomes are still recorded as pass. No early stopping, seed
  dropping or threshold adjustment occurred.
- **Diagnostics:** on selected-cell A2 histories across stages, states mostly
  stay inside the spline support (minimum `inside3_frac` 0.99814 confirm,
  0.99870 major; max `|z|` 4.26), with limited negative-slope fractions (max
  0.0528 confirm, 0.0226 major) and bounded coefficient L2 (max 5.72 confirm,
  6.41 major). These are descriptive fixed-probe facts, not constraints or
  circuit evidence.
- **No circuit-sharing or efficiency-generalization claim:** function-shape
  similarity is not circuit sharing; lower gate-acquisition CPU is not proof of
  reusable specialized computation or hardware-independent efficiency.

## 7. Verification, provenance and preserved failures

The frozen `src/phase1_kernel_verify.py` hash still matches the manifest; its
post-run FAIL was purely a field-name bug in the checker (`verdict` vs actual
`diagnostic_verdict`), preserved as `verification_v1_fail.{json,csv}`. Verifier
v2 fixed only that name; after exploration it passed 13/13, then its
confirmation recomputation failed only because verifier-side paired decision
dictionaries lacked the published `raw_ratio` key; preserved as
`verification_v2_fail.{json,csv}`. Verifier v3 adds that key with identical
numerical values, tolerances, thresholds and decisions, and passed **20/20**:
manifest hashes (23 text files), dataset regeneration (max target tolerance
1e-15), fresh-seed disjointness, prior v1/diagnostic invariance (zero hash
mismatches), full 180/40/100 grids and records, 8,640 checkpoint replays, kernel
equivalence on 108 new checkpoints (max forward `2.623e-15`, loss `4.684e-17`,
grad_w `5.301e-15`, grad_c `1.284e-14`, tol 1e-12), independent decision
recomputations (PASS/PASS/PASS), external archive manifest integrity (8,966
files, 473,953,185 bytes) and ledger 180+320=500/2000.

Frozen manifest `kernel_manifest.json` was not modified after commit `86a4104`.
No v1 or diagnostic files were modified. Complete checkpoints/records remain in
external archive `~/ARC_Library/ARC_AOS_phase1_kernel_v1` with every file hashed
in `experiments/phase_01_kernel_v1/archive_manifest.csv`.

Stage totals: exploration full CPU sum 759.14 s (sum wall 782.27 s; elapsed
261.7 s with 3 workers); confirmation 227.28 s (233.06 s; elapsed 233.2 s);
major 561.55 s (575.95 s; elapsed 576.3 s). Kernel-v1 total 1,547.97 CPU-s;
cumulative ARC-AOS 500/2000 learning attempts.

## 8. Continuation boundary

Kernel v1 is complete and frozen. Its preregistered protocol ends here; it does
not automatically authorize Phase 2. Any Phase 2 or other next-step training
must be separately preregistered with its own question, frozen plan/config,
fresh seeds, predeclared thresholds/gates, bounded run budget and independent
verification before launch, and must not alter or supersede the v1, diagnostic
or kernel-v1 verdicts.
