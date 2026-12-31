# Width1024-class separate-W sequential ARC on fresh next128 20MiB full epoch (negative scaling)

Study `sc_seq_next128_v1` (2026-12-31). Scales the positive small-width
separate ingestion/autonomous W derived direction to width1024-class on the
existing fresh next128 20MiB-train full-epoch split (20,971,520 windows =
batch4096×5120 updates, val/test eval8192, vocab16 context8 simplex15 15-bit
output prep4). Frozen `arc/core.py` untouched. Fixed lr1e-3->1e-4 AdamW wd0.01,
no lr/schedule tuning; seeds0,1. `verify_seq_ts_next128.py` **7/7 PASS**.

## Protocol / budgets

Sequential prestate fixed-B[N,4] ingestion of8 context tokens then prep4+15
readout autonomous steps (27 transitions):
- **seq_sep_w724**: width724, params **1,048,352** (~packed/TF1024 1,048,576/
  1,048,112), MAC **14,175,920 = 0.7116x** packed ARC1024 MAC19,922,944.
- **seq_sep_w1024**: width1024, params **2,097,152** (2x), MAC **28,344,320 =
  1.4227x** packed.
- Existing fresh next128 packed ARC1024 (EMA.995) seeds0/1:
  `0.712646/1.266429` and `0.714600/1.267137`; matched TF: `0.716675/1.225941`
  and `0.716064/1.226412`; strong TF lr2: `0.712769/1.251943` and
  `0.709351/1.259641`. Walls: packed ARC1024 ~724s; matched TF ~367s.

## Results (mean over seeds0,1; test eval8192)

| variant | params | MAC | test token mean ± sd | test BPC mean ± sd | wall s |
|---|---:|---:|---:|---:|---:|
| seq_sep_w724 | 1,048,352 | 14,175,920 | 0.572388 ±0.195594 | 1.971822 ±0.976289 | 643.4 |
| seq_sep_w1024 | 2,097,152 | 28,344,320 | 0.324768 ±0.006301 | 3.147260 ±0.004455 | 1008.7 |

Per-seed:
- w724 seed0 **collapses** to token0.4341/BPC2.6622; seed1 reaches
  `0.7107/1.2815` (still loses to both packed ARC1024 seeds and matched TF on
  both metrics; vs strong TF seed1 token +0.14pt but BPC worse).
- w1024 both seeds collapse near `0.329/3.144` and `0.320/3.150`, far below
  packed ARC1024/matched TF/strong TF and context8-majority0.725830.

## Interpretation / limits

- **Negative at width1024-class with fixed lr**: separate-W's small-width wins
  do not survive naive scaling to width724/1024 at lr1e-3; huge seed variance
  at w724 and consistent optimization collapse at w1024. Width-dependent
  learning-rate/stability tuning is required before any scaled claim.
- Wall training time: w724 643s (0.89x packed ARC1024 but1.75x matched TF);
  w1024 1009s (1.39x packed,2.75x matched TF). No speed/frontier win.
- Derived sequential interface, seeds0,1 only, fresh20MiB slice; not Original
  ARC and no frontier-scale LM comparison.
