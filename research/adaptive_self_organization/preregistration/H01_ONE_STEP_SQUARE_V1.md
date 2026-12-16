# H01 one-step square v1 — zero-learning verification preregistration

Status: fixed before running the final verification. Date 2026-12-16
Asia/Tokyo. This is a **zero-new-learning** analytic/numerical check, not a
training study. It creates no new task-learning attempts and does not change
the ARC-AOS learning ledger (currently 1,244/2000).

## Question

The supplied research-idea ledger states (topic H01, paraphrased): an adaptive
activation can realize a pure square `u^2` in one internal update near the
origin, whereas the fixed bounded activation cannot. This study asks whether
that statement is true for the frozen ARC architecture, with the fixed readout
`(h[12]-h[13])/sqrt(2)`, one scalar input `u`, and one synchronous update.

Two claims are tested separately:

- **F1 (fixed activation):** with `h0[0]=u/2`, `W` arbitrary, the fixed bounded
  piecewise-quadratic activation, and one update, the readout cannot equal
  `u^2` on any open interval around 0.
- **A1 (adaptive activation):** with the frozen A2 anchored compact-cubic
  adaptive activation (8 coefficients per neuron), width 14, one update, there
  exist finite `W` and coefficient rows such that the readout equals `u^2` to
  FP64 precision on `u in [-0.5, 0.5]`.

## Fixed protocol

- Architecture: width 14, `x[:,0]=u/2`, all other input coordinates zero,
  `W` zero except `W[12,0]=a` and `W[13,0]=b`, one update, A2 K1 kernel for the
  adaptive case and `arc/core.py` activation for the fixed case.
- Grid: 1,001 equally spaced `u` in `[-0.5, 0.5]`.
- Fixed search: deterministic grid `a,b in [-4,4]` with 201 values each,
  minimizing the maximum absolute residual `max_u |readout(u)-u^2|`. This is a
  witness search, not a proof; the proof is the central-region coefficient
  identity below.
- Adaptive construction: set `a=b=1`, `c13=0`, and solve the linear
  least-squares system for `c12` that matches `u^2` at the four design points
  `u = -0.5, -0.25, 0.25, 0.5`. Because the one-step output is exactly cubic in
  `u` on the central interval, matching four points determines the cubic; the
  residual is then evaluated on all 1,001 grid points.
- Decision rule:
  - F1 supports the claim if the central-region linear and quadratic
    coefficients cannot simultaneously equal 0 and 1 for any finite `a,b`, and
    the best grid witness has max residual > 1e-6.
  - A1 supports the claim if the max residual on the 1,001-point grid is
    <= 1e-12 and all preactivations for the design stay in `[-0.5,0.5]`.
  - Any other outcome is reported as FAIL or INCONCLUSIVE without changing the
    rule.
- Independent verification: a separate script reloads the JSON/CSV, recomputes
  the fixed coefficient contradiction, rebuilds the adaptive network from the
  stored `W` and `c`, and checks the residuals. It also checks the artifact
  hashes.

## Limits

This is a one-input, one-update representability check on a bounded interval.
It does not show that gradient training finds such a construction, that the
construction is robust outside the interval, that it generalizes to two inputs,
or that it yields lower training/inference cost. It is not evidence for
circuit sharing or architecture superiority. `arc/core.py` is imported
unchanged; the adaptive activation is exclusive to ARC-AOS.

## Artifacts

- `src/h01_one_step_square.py` — construction and measurement.
- `src/h01_one_step_square_verify.py` — independent replay.
- `experiments/h01_one_step_square_v1/` — `result.json`, `grid.csv`,
  `manifest.json`, verifier output, `README.md`.
- `reports/H01_ONE_STEP_SQUARE_V1.md` — result report.
