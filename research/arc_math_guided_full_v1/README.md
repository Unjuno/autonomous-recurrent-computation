# Full-epoch validation of math-guided scale1.5 initialization and orthogonality penalty1e-3

Follow-up to `arc_math_guided_init_v1` (seed0/1024-update pilots). Same real
64MiB TinyStoriesV2-GPT4-train prefix, 32MiB train split =33,554,432 context8
windows, val16,777,208 / test16,777,200, full epoch batch4096×8192 updates;
width768 simplex15 prep4 H19 sigma0.5 lr8e-4->8e-5, exact fast phi backend
(verified fwd/loss0, grad8.88e-16), fixed Original ARC (`arc/core.py`
unchanged). Tests:
1. Fixed-port/memory initialization pilots (identity and neutral pair on
   fixed ports 12,13), seed0 1024 updates (4.19M windows).
2. Full-epoch seeds0,1 with `init_scale=1.5` orthogonal initialization.
3. Full-epoch seeds0,1 with orthogonality penalty
   `(1/N)||WW^T-I||_F^2` coefficient1e-3.
Baseline lr8-e4 orth scale1.0 no penalty full n=3 reused from
`arc_tinystories_w768_lr8_v1`; matched TF w768 n=3 and stronger1.5x TF n=1
same-data references reused from prior studies.

## Fixed-port / memory-block pilots

Same protocol as prior pilot, seed0/1024 updates; baseline orth scale1.0 is
val0.66577/1.49855.

| fixed-port/memory init | val token | val BPC | test token | test BPC | EMA.99 test tok / BPC |
|---|---:|---:|---:|---:|---:|
| identity `W=I` | 0.22766 | 3.67101 | 0.22913 | 3.67200 | 0.22974 / 3.67543 |
| neutral12 (neutral pair on ports12,13 + orth elsewhere) | 0.45044 | 2.60955 | 0.44409 | 2.62962 | 0.44153 / 2.65348 |

Both fixed-port constructions collapse badly relative to random orthogonal
initialization (negative outcomes preserved): identity provides no temporal
mixing/port decoding, and putting the constructed neutral pair directly on
the fixed ports conflicts with the ±1 fixed input encoding on those same
coordinates, blocking useful representation. Constructed math memory blocks
need an input-compatible encoding/port placement; naive port-overwrite is not
a viable initialization.

## Full-epoch results

Full epoch batch4096×8192 =33,554,432 windows, seeds0,1. Baseline same-seed0,1
reference from published `arc_tinystories_w768_lr8_v1`: EMA.995
0.70569/1.27749, raw0.70429/1.28859.

| arm (seeds0,1) | test token | test BPC | EMA.99 token/BPC | EMA.995 token/BPC |
|---|---:|---:|---:|---:|
| baseline orth scale1.0 (same seeds0,1) | 0.70429 | 1.28859 | 0.70453 / 1.27890 | **0.70569 / 1.27749** |
| full init scale1.5 | 0.70258 | 1.28958 | 0.70306 / 1.28118 | 0.70416 / 1.28014 |
| full orth penalty1e-3 | 0.70062 | 1.29158 | 0.70203 / 1.28206 | 0.70227 / 1.28066 |

- **Both math-guided candidates fail to transfer from 1024-update pilots to
  full epochs.** Scale1.5 is worse than baseline same seeds on both raw and
  EMA.995 token+BPC (EMA.995 -0.15pt / +0.0027 BPC worse); penalty1e-3 is
  worse on both raw/EMA.99/EMA.995 token+BPC. Negative outcomes preserved; no
  promotion.
- Speed: matched TF architecture batch1 9.09x/9.25x faster, batch512
  1.53x/1.58x faster than scale1.5/penalty1e-3 ARC (random-init TF timing).

## Verification

`verify_math_guided_full.py`: **11/11 PASS** (core hash, fast backend equiv,
data/baselines, identity/neutral12 collapse pilots protocol/values, full
scale1.5/pen1e3 protocol/accounting/summary/curves, worse-than-baseline
same-seed assertions, speed JSON/ratios). `verify_fast_backend.py` PASS.
All prior verifiers pass; `verify_all_work.py` 658/658.

## Limits

Same64MiB prefix/32MiB train split; new full arms seeds0,1 (baseline n=3);
matched/strong TF references reused same data; no frontier-scale LM locally.
