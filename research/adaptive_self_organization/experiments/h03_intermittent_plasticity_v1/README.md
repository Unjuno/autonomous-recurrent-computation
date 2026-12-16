# H03/R09 intermittent plasticity v1 — preregistered training study

Status: **COMPLETE — verdict `H03_INTERMITTENT_PLASTICITY_NOT_SUPPORTED`**;
independent verifier **PASS 7/7**. New learning attempts: **36**; cumulative
ARC-AOS ledger **1,280/2000** (remaining 720).

Files:

- [`result`/analysis](analysis.json): verdict, per-arm metrics, criteria.
- [`runs.csv`](runs.csv): 36-run summary.
- [`runner.log`](runner.log): training log.
- [`h03_manifest.json`](h03_manifest.json): pre-run frozen hashes (8 text
  files + fresh dataset SHA256 `7aa467e63f72fe4580b9874647aa1b7031e7edabe606598b21c8dbd1f5f56290`).
- [`archive_manifest.csv`](archive_manifest.csv): 73 external files / 894,149
  bytes (dataset, 36 records, 36 final checkpoints).
- [`verification.json`](verification.json): independent verifier output.
- Preregistration: [`../../preregistration/H03_INTERMITTENT_PLASTICITY_V1.md`](../../preregistration/H03_INTERMITTENT_PLASTICITY_V1.md)
- Full report: [`../../reports/H03_INTERMITTENT_PLASTICITY_V1.md`](../../reports/H03_INTERMITTENT_PLASTICITY_V1.md)

## Question and design

Does freezing activation-shape coefficients `c` after an initial 1,000-update
exploration phase (`W` still trained) preserve final quality, and does a
scheduled re-adaptation interval help? Width 14, K1 A2, 6,000 updates, fresh
data seed 2026122700, fresh model seeds 2026122701–2703, 4 families × 3 seeds
× 3 schedules = 36 runs:

- **ALWAYS**: update `W` and `c` at every update 1..6000 (control).
- **FROZEN_AFTER_1000**: update `W,c` 1..1000; freeze `c` 1001..6000 (`W`
  updates every step).
- **PERIODIC_1000**: update `W,c` 1..1000, freeze `c` 1001..3000, re-adapt `c`
  3001..4000, freeze `c` 4001..6000 (`W` every step).

All-output validation/test NMSE gate `<=0.01`. Predeclared verdict
`H03_INTERMITTENT_PLASTICITY_SUPPORTED` requires FROZEN final test pass >=11/12,
FROZEN median final mean test NMSE <= `1.25*ALWAYS + 1e-4`, and FROZEN pass
count >= ALWAYS pass count.

## Results

| Arm | Val pass | Test pass | Median final mean test NMSE | Median CPU s | Median wall s |
|---|---:|---:|---:|---:|---:|
| ALWAYS | 12/12 | **12/12** | **0.000204** | 3.391 | 3.451 |
| FROZEN_AFTER_1000 | 10/12 | **10/12** | **0.001677** | 3.008 | 3.060 |
| PERIODIC_1000 | 11/12 | **11/12** | 0.000533 | 3.094 | 3.150 |

- Paired FROZEN/ALWAYS mean-test-NMSE ratio median: **4.075** (range reported
  in analysis.json).
- FROZEN failures: `nonpolynomial` seeds 2026122701 and 2026122702 (2 of 3
  nonpolynomial runs failed the all-output gate); PERIODIC failure:
  `nonpolynomial` seed 2026122702. All three other families passed 3/3 in
  every arm.
- Criteria: pass>=11/12 **false**; median ratio criterion **false**;
  pass>=ALWAYS **false** → **`H03_INTERMITTENT_PLASTICITY_NOT_SUPPORTED`**.
- Training CPU was modestly lower under frozen `c` (median 3.008 vs 3.391 s,
  ~11% lower) but with worse quality; scheduled re-adaptation recovered one
  of the two frozen nonpolynomial failures and improved median NMSE to
  0.000533, still worse than ALWAYS and 11/12 vs 12/12 passes.

## Verification

Independent `h03_verify.py` **PASS 7/7**: pre-run manifest + dataset hashes,
full 73-file archive hash/size verification, 36-run grid/records, final
checkpoint quality replay (max diff 0.0), schedule-snapshot audit (frozen
windows exactly unchanged, periodic re-adaptation changed, ALWAYS changed,
`W` changed), analysis/verdict/ledger recomputation.

## Limits

One width (14), one base method (K1 A2), four synthetic families, three fresh
seeds, 6,000 updates, one CPU/backend. PERIODIC is time-scheduled, not
anomaly-triggered; no reward, specialist circuit, basis-formation or inference
claim. Negative result for this simple freezing schedule does not rule out
other intermittent-plasticity designs; any new design must be a new separately
preregistered version within remaining budget.

## Reproduction

```powershell
python research\adaptive_self_organization\src\h03_freeze.py
python research\adaptive_self_organization\src\h03_runner.py
python research\adaptive_self_organization\src\h03_archive_manifest.py
python research\adaptive_self_organization\src\h03_verify.py
```
