# Nonpolynomial failure decomposition and horizon/time rescue (v1)

Targeted diagnosis of the failing nonpolynomial family from
`research/arc_multifamily_pilot_v1` and `research/arc_ema_robust_v1`. Frozen
Original ARC (`arc/core.py` unchanged, text SHA256
`888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597`); no
architecture change.

## Diagnosis from committed data

Per-output analysis of `arc_multifamily_ema_v1_runs.csv` shows the failure is
concentrated in output0 `0.5*sin(pi*u)` at time column 1:
- N56 raw median per-output NMSE: `[0.01851, 7.94e-4, 4.41e-5]`
- N112 raw: `[0.01614, 6.02e-4, 5.53e-5]`
- `abs(v)` and `u/(1+v^2)` already pass; `sin(pi*u)` causes the max.

## Rescue protocol (`nonpoly_rescue_pilot.py`)

- Same input distribution/split sizes (`u,v ~ U[-1,1]`, 2048/512/2048, fixed
  data seed 9700), 4 fresh model seeds 9701-9704, FP64 CPU, batch 32, AdamW
  wd0.01 + cosine lr3e-3->3e-4, clip1. Each trajectory evaluates raw and
  EMA(0.99) weights.
- Configs (width, horizon, active zero-based output columns, target order):
  - `sin_h6_w112/224`: single target sin at time column1, horizon6, 6000 updates.
  - `sin_h12_w112/224`: single target sin at later column11, horizon12, 6000.
  - `sin_h6_12k_w112`: sin single at column1, horizon6, 12000 updates.
  - `nonpoly_h12_w112/224`: (sin, abs, rational) at columns 3,7,11, horizon12.
  - `sin_last_w112/224`: (abs, rational, sin) at columns 1,3,5, horizon6.
- All thresholds are test max-over-output NMSE <=0.01; no test-based selection.

## Results (`arc_nonpoly_rescue_v1_*`)

| config | width | horizon / times | updates | raw test med (pass) | ema099 test med (pass, wins) |
|---|---:|---|---:|---:|---:|
| sin_h6_w112 | 112 | 6 / [1] | 6000 | 5.57e-3 (4/4) | 5.57e-3 (4/4, 3/4) |
| sin_h6_w224 | 224 | 6 / [1] | 6000 | 4.19e-3 (4/4) | 4.11e-3 (4/4, 3/4) |
| sin_h12_w112 | 112 | 12 / [11] | 6000 | **1.22e-5 (4/4)** | **6.19e-6 (4/4, 4/4)** |
| sin_h12_w224 | 224 | 12 / [11] | 6000 | **1.41e-4 (4/4)** | **9.53e-5 (4/4, 4/4)** |
| sin_h6_12k_w112 | 112 | 6 / [1] | 12000 | **6.82e-4 (4/4)** | 6.61e-4 (4/4, 3/4) |
| nonpoly_h12_w112 | 112 | 12 / [3,7,11] | 6000 | **7.11e-4 (4/4)** | **5.04e-4 (4/4, 3/4)** |
| nonpoly_h12_w224 | 224 | 12 / [3,7,11] | 6000 | **8.05e-4 (4/4)** | **5.25e-4 (4/4, 4/4)** |
| sin_last_w112 | 112 | 6 / [1,3,5] | 6000 | 6.63e-3 (4/4) | 6.60e-3 (4/4, 3/4) |
| sin_last_w224 | 224 | 6 / [1,3,5] | 6000 | 7.36e-3 (4/4) | 7.23e-3 (4/4, 2/4) |

Findings:

1. **Isolation passes at h6:** training only sin at the earliest output (column1)
   reaches 5.57e-3 (w112) / 4.19e-3 (w224), 4/4 pass, versus ~0.016 inside the
   three-output N56/N112 nonpolynomial task. Multi-output interference is part of
   the failure, but the error is shallowly passing.
2. **Later interior time is the strongest lever:** moving the single sin target
   to column11 (horizon12) lowers median NMSE to 1.22e-5 (w112, **~450x lower**
   than sin_h6_w112) and 1.41e-4 (w224, ~30x lower), 4/4 pass at both widths;
   EMA(0.99) lowers both further (6.19e-6 / 9.53e-5, 4/4 paired wins).
3. **Longer training also helps at fixed h6:** 12000 updates at w112 reduces
   sin median from 5.57e-3 to 6.82e-4 (>8x), 4/4 pass, though still far worse
   than the horizon12 result.
4. **The full nonpolynomial family is rescued by horizon/time placement:**
   `nonpoly_h12` passes 4/4 at both widths with median 7.11e-4 (w112) and
   8.05e-4 (w224), ~16-19x lower than the h6 medians 0.01329/0.01322; all three
   outputs pass. EMA(0.99) lowers medians further to 5.04e-4/5.25e-4.
5. **Port/target swap at h6 (`sin_last`) passes 4/4 at both widths** but the max
   error moves to the early output0 `abs(v)` (~6.3e-3-7.4e-3), while sin at
   later output2 is small (<1e-3). Thus the difficulty is allocating a smooth
   oscillatory function to the earliest readout under shared multi-output
   training, not a hard inability to fit sin; moving it later or adding horizon
   steps resolves it.

Cost accounting: horizon12 doubles inference MAC/ex relative to horizon6
(e.g., N112 150,528 vs 75,264); the rescue is a horizon/time-budget effect, not
free efficiency. 12000-update rescue doubles training updates. No architecture
or parameter-count change; all experiments remain fixed Original ARC.

## Verification

`verify_nonpoly_rescue.py`: **11/11 PASS** (core hash, 36-run matrix, protocol /
accounting / per-output max consistency, summary/CSV consistency, all rescue
pass/wins/depth/rescue-magnitude checks).
