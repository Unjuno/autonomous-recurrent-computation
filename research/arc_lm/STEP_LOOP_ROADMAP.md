# Step-loop ARC LM: roadmap to a frontier-scale method

Status 2026-12-22. Derived-architecture series (not Original ARC; see
AUDIT_ORIGINAL_ARC_DEVIATIONS.md). Evidence in `results/`.

## What is established (measured)

- The step-loop core (each ARC step's fixed scalar readout is also the next
  step's input; state h of width w is the whole memory, so O(w) memory and no
  KV cache) trains at width 64: 3-seed val bpc 2.982 +/- .023, test
  3.017 +/- .024 (lr 3e-3, 1,000 steps, 10 inner steps).
- Width 128 diverges at every tested lr (1e-4, 1e-3, 3e-3) with 10 inner
  steps: a width-specific instability, not an lr choice.
- Step-to-step feedback at width 64 is neutral to slightly negative
  (3.009 vs 3.046 val bpc).

## Hypothesis for the instability (first principles)

The per-token map is 10 compositions of z -> gelu(W z + b): its Jacobian is
a product of 10 matrices diag(gelu') W. With orthogonal W the gain is
determined by gelu' and the state norm; larger width increases the number of
near-unit singular directions, so the product's spectral radius crosses 1 and
the trajectory (and BPTT) explodes. Learning-rate reduction alone cannot
restore a spectral-radius crossing.

## Planned tests with decision rules

1. Fewer inner steps (4, 2) at width 128: if stable, the instability is
   amplification-driven; then tune inner steps vs bpc.
2. Spectral constraint on W (renormalize ||W||_2 <= rho after each step;
   optimization-side, architecture unchanged): if it stabilizes width 128/256
   without bpc loss, keep it as the default.
3. Feedback-strength schedule (0 -> 1): if feedback helps only early, a
   schedule should beat both fixed arms.
4. If none stabilizes width > 64: the step-loop architecture is width-capped
   at this interface, and the next lever is the number of readout times
   (output multiplexing), which was the only effective lever in the
   Original-ARC interface study (13 bits .3788 vs 10 bits .3490).

## Long-run aim

Reach a frontier-scale method by scaling width with a stable update rule
and evaluating on larger corpora - not claimed yet; every current number is
a tiny-Shakespeare proxy. Keep failures and record each verdict in the
README.
