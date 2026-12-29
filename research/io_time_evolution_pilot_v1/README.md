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

## Limits
Pilot only: one task family, width28, 8 seeds, CPU NumPy, clamped-input delivery
is a derived IO variant not present in frozen `arc/core.py`; no Transformer
comparison and no claim of general learning advantage. Next pilots should use
finer checkpoint grids, harder/longer tasks, and alternative input-evolution
forms (time-varying boundary writing, token-state input) with total-cost
accounting.
