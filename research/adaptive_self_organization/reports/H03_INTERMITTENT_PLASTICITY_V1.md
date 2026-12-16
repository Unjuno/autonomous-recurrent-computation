# H03/R09 intermittent plasticity v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Preregistration:
[`../preregistration/H03_INTERMITTENT_PLASTICITY_V1.md`](../preregistration/H03_INTERMITTENT_PLASTICITY_V1.md);
experiment index:
[`../experiments/h03_intermittent_plasticity_v1/README.md`](../experiments/h03_intermittent_plasticity_v1/README.md);
ledger: [`../HYPOTHESIS_LEDGER.md`](../HYPOTHESIS_LEDGER.md).

## Verdict

**COMPLETE — `H03_INTERMITTENT_PLASTICITY_NOT_SUPPORTED`** (independent
verifier **PASS 7/7**). New learning attempts: **36**; cumulative ledger
**1,280/2000** (remaining 720).

In a fresh 36-run width-14 K1 A2 study, permanently freezing per-neuron
activation-shape coefficients after update 1,000 (`W` still trained) degraded
quality: test pass 10/12 vs 12/12 for ALWAYS, median final mean test NMSE
0.001677 vs 0.000204 (paired ratio median 4.075), failing all three
predeclared primary criteria. A scheduled 1,000-update re-adaptation window
(PERIODIC) partially recovered quality (11/12 pass, median 0.000533) but did
not reach ALWAYS. Training CPU median was modestly lower for FROZEN (3.008 s
vs 3.391 s, about 11%) and PERIODIC (3.094 s vs 3.391 s, about 9%), but much
of that difference is simply skipping coefficient-gradient computation and
updates, not an inference or architecture efficiency gain.

## Frozen design

- Fresh data seed 2026122700, fresh model seeds 2026122701–2026122703,
  width 14, horizon 6, K1 A2 anchored cubic spline, active outputs 2/4/6,
  batch 32, 6000 updates, Adam lr 0.001, joint clip 1.0, validation at
  updates 0/1000/3000/4000/6000, test at 6000.
- Schedules: ALWAYS (update W,c every step), FROZEN_AFTER_1000 (update W,c
  1..1000; c frozen 1001..6000), PERIODIC_1000 (W,c 1..1000; c frozen
  1001..3000; c updated 3001..4000; c frozen 4001..6000; W all steps).
- Gate: all-output validation and test NMSE <=0.01.
- Primary criteria: FROZEN test pass >=11/12, FROZEN median final mean test
  NMSE <= 1.25*ALWAYS median + 1e-4, FROZEN pass >= ALWAYS pass.

## Results

| Arm | Val pass | Test pass | Median final mean test NMSE | Median CPU s | Median wall s |
|---|---:|---:|---:|---:|---:|
| ALWAYS | 12/12 | **12/12** | **0.000204** | 3.391 | 3.451 |
| FROZEN_AFTER_1000 | 10/12 | **10/12** | **0.001677** | 3.008 | 3.060 |
| PERIODIC_1000 | 11/12 | **11/12** | 0.000533 | 3.094 | 3.150 |

- Paired FROZEN/ALWAYS final mean test NMSE ratio median: **4.075**.
- Per-family test pass: ALWAYS all 3/3; FROZEN polynomial 3/3, nonpolynomial
  1/3 (seeds 2026122701/2026122702 failed the all-output gate), recurrent 3/3,
  mixed 3/3; PERIODIC polynomial 3/3, nonpolynomial 2/3 (seed 2026122702
  failed), recurrent 3/3, mixed 3/3.
- Predeclared criteria outcome: `frozen_test_pass_ge_11_of_12=false`,
  `frozen_median_nmse_le_1p25_always_plus_1e-4=false`,
  `frozen_test_pass_ge_always=false` → `H03_INTERMITTENT_PLASTICITY_NOT_SUPPORTED`.

## Verification

`src/h03_verify.py` PASS 7/7:
- pre-run `h03_manifest.json` hashes of 8 text files and fresh dataset
  (`7aa467e63f72fe4580b9874647aa1b7031e7edabe606598b21c8dbd1f5f56290`);
- full `archive_manifest.csv` check: **73 files / 894,149 bytes**, 0 mismatches
  (dataset, 36 run JSON records, 36 final checkpoints);
- 36-run grid and records all `ok`;
- final checkpoint validation/test NMSE replay max difference **0.0**;
- schedule snapshot audit: FROZEN c snapshots exactly unchanged over frozen
  windows, PERIODIC c changed only in re-adaptation window, ALWAYS changed at
  every window, `W` changed in all arms;
- analysis/verdict/ledger recomputation (36 new attempts, 1,244 + 36 = 1,280
  <= 2,000).

## Limits and non-claims

- One width (14), one base method (K1 A2), four synthetic families, three
  fresh seeds, 6,000 updates, one CPU/backend.
- PERIODIC_1000 is time-scheduled, not anomaly-detected re-adaptation; no
  reward-driven or structural circuit reorganization was tested.
- The modest training-CPU reduction from skipping `c` gradients/updates is
  not an inference-efficiency or architecture-superiority claim; quality was
  worse under freezing.
- Negative result for this specific freezing schedule; other intermittent
  plasticity designs, H04/H06/H08–H11/H14/H15 and R05/R07–R10/R12/R14/R16/R17
  remain open and require new separately preregistered studies or new
  architectures/baselines within the remaining 720/2000 learning budget.
