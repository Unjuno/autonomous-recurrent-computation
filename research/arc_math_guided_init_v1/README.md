# Math-guided initialization and spectral regularization pilots

First pilots translating analytical studies I–IV into training hyperparameters
(no architecture change, `arc/core.py` untouched). Data: same64MiB TinyStories
train prefix (32MiB train split), width768 simplex15 prep4 H19 sigma0.5
lr8e-4->8e-5, exact fast phi backend (equivalent to arc_core_torch <=1e-15),
seed0, 1024 updates=4,194,304 windows (12.5% sample), validation selection.

Motivation from the math record:
- I-05/II-06: rank/singular values and nonnormal transient amplification tie
  weighted dynamics to conditioning, motivating spectral-scale initialization.
- III-03/III-06/IV-01/IV-03/IV-06: fixed readout capacity, directional gain,
  saturation, stable/neutral memory and finite-precision drift motivate
  testing nondefault initial spectra and orthogonality/spectral regularization.
- We test only initial weight scale and orthogonality penalty here; fixed-port
  memory block initialization is left for follow-up.

| pilot | init | init scale | orth penalty | val tok | val BPC | test tok | test BPC | EMA.99 test tok / BPC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| baseline prior orth (seed0) | orthogonal | 1.0 | 0 | 0.66577 | 1.49855 | 0.66187 | 1.49462 | 0.66150 / 1.48706 |
| scale0.5 | orthogonal | 0.5 | 0 | 0.57837 | 1.92627 | 0.57214 | 1.95700 | 0.56714 / 1.95720 |
| **scale1.5** | orthogonal | **1.5** | 0 | **0.67029** | **1.49443** | **0.66357** | 1.50937 | **0.66785** / 1.49591 |
| orth penalty1e-4 | orthogonal | 1.0 | 1e-4 | 0.66565 | 1.49855 | 0.66150 | 1.49443 | 0.66223 / 1.48692 |
| orth penalty1e-3 | orthogonal | 1.0 | 1e-3 | 0.66638 | 1.49730 | 0.66174 | **1.49198** | 0.66028 / **1.48578** |

Findings (seed0 pilots; no full retraining yet):
- **init scale0.5 collapses** validation token/BPC (0.578/1.926 vs base
  0.666/1.499): negative.
- **init scale1.5 improves validation token +0.45pt and validation BPC -0.0041**
  vs base, and test token +0.17pt/EMA token +0.64pt, but **test BPC worsens
  +0.0148 and EMA BPC +0.0089**. Mixed positive-validation/test-tradeoff;
  candidate for future full multi-seed validation confirmation, not promoted.
- **orthogonality penalty1e-4** is near-neutral/mixed (val token slightly
  lower; test/EMA BPC tiny improvement).
- **orthogonality penalty1e-3** slightly improves validation both metrics and
  test BPC (-0.0026) / EMA BPC (-0.0013), but test/EMA token slightly lower.
  Mixed; not promoted.
- Penalty implementation verified gradient: derivative of
  `(1/N)||WW^T-I||_F^2` is `4/N (WW^T-I)W` (max diff 2.8e-14 CPU check).
- No speed measurement in this pilot (architecture/fast backend unchanged).

## Verification

`verify_math_guided_init.py`: **9/9 PASS** (frozen core hash, fast backend
equivalence, data/baselines, all4 pilot protocols/metadata/summary/curves,
baseline prior pilot, negative scale0.5, mixed scale1.5, mixed penalties).
`verify_fast_backend.py` PASS.

## Limits

Pilot seed0 only, 1024 updates (12.5% sample), width768 fixed; no full-epoch
retraining of promising scale1.5 / penalty1e-3 yet; fixed-port block
initialization not tested here; no frontier LM.
