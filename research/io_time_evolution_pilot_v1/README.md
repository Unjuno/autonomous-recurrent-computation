# Input-side IO time-evolution pilot (2026-12-30)

Derived input-delivery pilot on **Original ARC** (`arc/core.py` unchanged:
single shared dense W, fixed bounded activation, fixed readout coords 12/13,
width 28, horizon 8). Task is the PS02 joint quadratic family:
`u^2` at t=2, `v^2` at t=4, `w^2` at t=6; inputs u,v,w ~ U(-0.5,0.5) in coords
0,1,2; train 2048 / val 512 / test 2048; batch32; FP64; Adam lr3e-3 clip1;
Gaussian init; 6000 updates; 8 seeds (9701-9708).

## Only difference across arms: input-side delivery
- `D=0` baseline: one-shot input placed at h0 coords 0..2, never re-applied.
- `D>0`: input coordinates 0..2 are clamped to the raw input values for the
  first D update steps (input-side IO over time); all other coordinates evolve
  under the same W and phi; after step D the trajectory is autonomous.
Same W, same total updates (6000), same horizon (8), same readout, same params/MAC.

## Results (`io_time_v1_summary.json`, `io_time_v1_runs.csv`)
| arm | pass val<=.01 | pass test<=.01 | median val max NMSE | median test max NMSE | median first val gate |
|---|---:|---:|---:|---:|---:|
| D0 baseline | 8/8 | 8/8 | 0.001995 | 0.001984 | 1000 |
| D1 | 8/8 | 8/8 | 0.002003 | 0.001907 | 1000 |
| D2 | 8/8 | 8/8 | 0.001638 | 0.001746 | 1000 |
| D4 | 8/8 | 8/8 | 0.001396 | 0.001424 | 1000 |
| D6 | 8/8 | 8/8 | 0.001342 | 0.001328 | 1000 |

- Final median test NMSE improves from 0.001984 (D0) to 0.001424 (D4, -28%)
  and 0.001328 (D6, -33%).
- Paired per-seed wins vs D0: D1 5/8, D2 4/8, D4 5/8, D6 5/8. Noisy pilot:
  median improves substantially but not every seed; threshold gate (0.01)
  crossing median stays at 1000 updates because the task is easy for all arms.
- D=0 gradient check against `arc.core.loss_grad` is exact (max diff 0.0).

## Pilot v1 limits
Pilot only: one task family, width28, 8 seeds, CPU NumPy, clamped-input delivery
is a derived IO variant not present in frozen `arc/core.py`; no Transformer
comparison and no claim of general learning advantage.

## Pilot v2: harder PS02 groups + fine checkpoints (`pilot_v2.py`)
Same fixed ARC and D-clamp protocol; groups common `(0.5(u+v)^2, uv, u^2+v^2)`
and heterogeneous `(u^2, uv, u^4)` at t2/t4/t6, width28 horizon8, 8 fresh seeds
(9801-9808), 6000 updates, val eval every 100 updates (61 checkpoints/run),
D=0,2,4,6,8. D0 gradient check vs `arc.core.loss_grad` exact 0.

| group | arm | pass test<=.01 | median val NMSE | median test NMSE | gate<=.01 med | paired wins vs D0 |
|---|---|---:|---:|---:|---:|---:|
| common | D0 | 8/8 | 0.001376 | 0.001261 | 400 | - |
| common | D2 | 8/8 | 0.000674 | 0.000767 | 400 | 5/8 |
| common | D4 | 8/8 | 0.000767 | 0.000733 | 400 | 5/8 |
| common | D6 | 8/8 | 0.000664 | 0.000713 | 400 | 5/8 |
| common | D8 | 8/8 | 0.000664 | 0.000713 | 400 | 5/8 |
| heterogeneous | D0 | 5/8 | 0.008761 | 0.008105 | 900 | - |
| heterogeneous | **D2** | **8/8** | **0.002519** | **0.002544** | 850 | **6/8** |
| heterogeneous | D4 | 4/8 | 0.009477 | 0.008663 | 800 | 4/8 |
| heterogeneous | D6 | 6/8 | 0.008673 | 0.008685 | 750 | 3/8 |
| heterogeneous | D8 | 6/8 | 0.008673 | 0.008685 | 750 | 3/8 |

- Common: D2-D8 reduce median test NMSE by ~39-43% and median gate<=0.01 by 50 updates; paired wins 5/8.
- Heterogeneous (harder): D0 only 5/8 pass; D2 reaches 8/8 pass, median test NMSE -69%,
  6/8 paired wins; D4/D6/D8 do not improve monotonically (task-dependent, noisy).
- D6 and D8 identical for these readouts because all target times t2,t4,t6 are within both clamp windows.

## Input representation alignment pilot (`pilot_align_v1.py`)
Scalar task u in [-0.5,0.5], targets u^2@t2 and u^4@t4, width28 horizon6, 8 seeds
(9901-9908), 6000 updates, fine checkpoints every 100. Same fixed ARC W/phi/readout.
Only initial placement changes: `coord0` = h0[0]=u vs `readout_pair` = h0 = r*u
(u/sqrt2 at 12, -u/sqrt2 at 13; input on the same differential readout path as output).

| arm | pass test<=.01 | median val NMSE | median test NMSE | gate<=.01 med | gate<=.001 med | wins vs coord0 |
|---|---:|---:|---:|---:|---:|---:|
| coord0 | 8/8 | 0.000613 | 0.000605 | 800 | 1150 | - |
| **readout_pair** | 8/8 | **0.000130** | **0.000117** | **450** | **900** | **5/8** |

Placing input in the same representation as the output path lowers median test NMSE
5.2x and speeds both gates (800->450, 1150->900) within the same params/MAC/architecture;
paired wins 5/8 (not universal across seeds).

## Limits (v2/align)
Small synthetic tasks, width28, CPU FP64, 8 seeds, single seed variance still noisy;
clamped-input and readout-pair input placement are derived IO pilots not present in
frozen `arc/core.py`; no broad language/Transformer comparison.
