# H01 one-step square v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Preregistration:
[`../preregistration/H01_ONE_STEP_SQUARE_V1.md`](../preregistration/H01_ONE_STEP_SQUARE_V1.md);
experiment index:
[`../experiments/h01_one_step_square_v1/README.md`](../experiments/h01_one_step_square_v1/README.md).

## Verdict

**PASS (zero-new-learning verification)**. With the frozen ARC architecture,
width 14, one scalar input `h0[0]=u/2`, one synchronous update and fixed readout
`(h[12]-h[13])/sqrt(2)`:

1. **Fixed bounded piecewise-quadratic activation cannot produce a pure square
   on an interval around 0 in one update.** On the central branch
   `phi(z) = z + z^2/2`, so with `W[12,0]=a`, `W[13,0]=b` and all other entries
   zero, the readout is

   `y(u) = (a-b) u / (2 sqrt(2)) + (a^2-b^2) u^2 / (8 sqrt(2))`.

   Pure `u^2` requires the linear coefficient to vanish (`a=b`) and the
   quadratic coefficient to equal 1 (`a^2-b^2 != 0`), a contradiction. The
   deterministic `201 x 201` search over `a,b in [-4,4]` found best max error
   **0.25** (at `a=b=-4`), far above the `1e-6` threshold.
2. **The A2 anchored compact-cubic adaptive activation (K1 kernel) does produce
   `u^2` to FP64 precision in one update.** With `a=b=1`, `c13=0` and
   `c12 = [1.0e-14, -2.7e-14, 5.1854497287, 0.9428090416, 0.9428090416,
   5.1854497287, 0, 0]`, the max absolute error over the 1,001-point grid
   `u in [-0.5,0.5]` is **5.83e-16** (threshold `1e-12`). Fitted cubic
   coefficients (ascending) are `[-1.2e-16, 1.1e-15, 1.0, -4.9e-15]`; the
   design matrix rank is 4 with max design residual `1.11e-16`; the maximum
   preactivation magnitude is `0.25`, inside the central interval.

The preactivation stays in `[-0.25,0.25]`, so both neurons remain on the
central cubic piece over the whole evaluated interval; the construction is
therefore an exact identity on that interval, not just a grid fit.

## Independent verification

`src/h01_one_step_square_verify.py` reloads the published JSON/CSV/manifest and
independently checks (7/7 PASS):

- version and zero new learning attempts;
- the fixed central-region coefficient contradiction over a 401x401
  `(a,b)` grid and the central formula against `arc.core.activation`
  (max diff `5.4e-20`);
- the stored fixed witness and an independent 101x101 coarse grid
  (both best max error `0.25`);
- adaptive reconstruction from stored `c12` on a 2,001-point grid
  (max error `5.83e-16`, preactivation `0.25`, Taylor jet `0,0,1,0` within
  `1e-9`);
- the 1,001-row CSV (max adaptive error `5.83e-16`);
- all 7 hashes in `h01_manifest.json`, including unchanged `arc/core.py`;
- verdict consistency.

Frozen manifest: `experiments/h01_one_step_square_v1/h01_manifest.json` (7
files: preregistration, 3 source scripts, `result.json`, `grid.csv`,
`arc/core.py`). Verifier output:
`experiments/h01_one_step_square_v1/verification.json`.

## What this does and does not show

- It verifies a **narrow representability claim**: on one bounded interval with
  one scalar input and one update, the A2 adaptive model class contains the
  pure square while the fixed model class does not.
- It does **not** show that gradient training finds this construction, that it
  generalizes outside `[-0.5,0.5]` or to multiple inputs, that the fixed model
  needs exactly two steps for every target, or that adaptive models train or
  infer more cheaply.
- It is not evidence of circuit sharing, functional specialization, reward
  optimization or architecture superiority, and it creates **0** new learning
  attempts (ledger remains 1,244/2000).
- The three source documents were re-shared in full on 2026-12-16. Their H01
  statement (“adaptive activation realizes the pure square in one step near
  the origin, while original ARC needed at least two steps”) is verified here
  for the adaptive one-step direction; the fixed “minimum two steps” direction
  is established by the existing minimal-horizon theorem in
  `theory/expressivity.md` / `research/analytic_difficulty` (`T=1+log2(d)`,
  six-edge witness attaining `T=2` for the square). The broader H01 ranking
  claim across activations remains partial. See
  [`../HYPOTHESIS_LEDGER.md`](../HYPOTHESIS_LEDGER.md) for all H/R items.

## Reproduction

```powershell
python research\adaptive_self_organization\src\h01_one_step_square.py
python research\adaptive_self_organization\src\h01_manifest.py
python research\adaptive_self_organization\src\h01_one_step_square_verify.py
```
