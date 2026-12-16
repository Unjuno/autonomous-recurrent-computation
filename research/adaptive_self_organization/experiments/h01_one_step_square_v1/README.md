# H01 one-step square v1 — zero-learning verification experiment

Status: **COMPLETE — PASS** (measurement decision `FIXED_ONE_STEP_PURE_SQUARE_IMPOSSIBLE;
ADAPTIVE_ONE_STEP_SQUARE_EXACT_FP64`; independent verifier **PASS 7/7**). This is a
zero-new-learning analytic/numerical check, not a training study. It adds **0** new
learning attempts; the ARC-AOS ledger remains **1,244/2000**.

Files:

- [`result.json`](result.json): construction, witnesses, residuals and verdict.
- [`grid.csv`](grid.csv): 1,001-point readouts and residuals.
- [`h01_manifest.json`](h01_manifest.json): frozen SHA256 for the 7 source/data
  files (including unchanged `arc/core.py`).
- [`verification.json`](verification.json): independent verifier output.
- Preregistration: [`../../preregistration/H01_ONE_STEP_SQUARE_V1.md`](../../preregistration/H01_ONE_STEP_SQUARE_V1.md)
- Full report: [`../../reports/H01_ONE_STEP_SQUARE_V1.md`](../../reports/H01_ONE_STEP_SQUARE_V1.md)

## Question

Using the frozen ARC architecture (width 14, dense `W`, one-shot input, one
synchronous update, fixed readout `(h[12]-h[13])/sqrt(2)`), with one scalar
input `h0[0]=u/2` and all other input coordinates zero:

- **F1 (fixed activation):** the fixed bounded piecewise-quadratic activation
  cannot output `u^2` exactly on an interval around 0 in one update.
- **A1 (adaptive activation):** the A2 anchored compact-cubic adaptive
  activation (`src/model_kernel_v1.py`, K1 kernel) can output `u^2` on
  `[-0.5, 0.5]` to FP64 precision in one update.

## Design

- `W` zero except `W[12,0]=a`, `W[13,0]=b`; `c=0` for the fixed case, `c13=0`
  and free `c12` (8 coefficients) for the adaptive case.
- Grid: 1,001 points in `[-0.5, 0.5]`.
- Fixed: analytic central-region identity plus a deterministic `201 x 201`
  grid search over `a,b in [-4,4]` for a witness minimizing max error.
- Adaptive: at `a=b=1`, solve the 4-design-point linear least-squares system
  for `c12`; since the one-update output is exactly cubic in `u` on the central
  interval, four points determine the cubic. Evaluate all 1,001 grid points.
- Verifier: independent replay of the algebra, the coarse fixed grid, the
  adaptive construction from stored coefficients, the CSV and all file hashes.

## Results

| Case | Evidence | Max abs error on `[-0.5,0.5]` |
|---|---|---:|
| Fixed activation | Central branch gives `y(u)=(a-b)u/(2√2)+(a^2-b^2)u^2/(8√2)`. Pure `u^2` requires `a=b` (zero linear term) and `a^2-b^2 ≠ 0` (unit quadratic term): impossible. Best grid witness `a=b=-4`. | 0.25 (1/4) |
| Adaptive A2 K1 | `a=b=1`, `c13=0`, solved `c12=[1.0e-14, -2.7e-14, 5.18545, 0.94281, 0.94281, 5.18545, 0, 0]` | **5.83e-16** |

Adaptive fitted cubic coefficients (ascending): `[-1.2e-16, 1.1e-15, 1.0,
-4.9e-15]`; preactivation max `0.25` (inside the central interval); design
matrix rank 4; design residual max `1.11e-16`.

## Limits

One scalar input, one update, one bounded interval, width 14. This is a
representability witness (`u^2 = 0 + 0*u + 1*u^2 + 0*u^3`), not evidence that
gradient training finds it, that it holds outside `[-0.5,0.5]`, that it lowers
cost, or that it shows circuit sharing or architecture superiority. The
source documents were re-shared in full on 2026-12-16; this experiment verifies
only the narrow H01 adaptive one-step claim and replays the fixed one-step
impossibility (the fixed minimum of two steps is established by the existing
minimal-horizon theorem in `theory/expressivity.md` /
`research/analytic_difficulty`). See
[`../../HYPOTHESIS_LEDGER.md`](../../HYPOTHESIS_LEDGER.md) for all H/R items.

## Reproduction

From `C:\Users\junny\ARC`:

```powershell
python research\adaptive_self_organization\src\h01_one_step_square.py
python research\adaptive_self_organization\src\h01_manifest.py
python research\adaptive_self_organization\src\h01_one_step_square_verify.py
```

The manifest must be regenerated only if the frozen source files are
intentionally revised into a new version; do not edit files listed in
`h01_manifest.json` in place.
