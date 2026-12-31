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

## Follow-up: orthogonal init + validation-only lr sweep (`verify_seq_ts_next128_sw.py`, `verify_seq_ts_next128_orth.py`)

To test whether collapse was optimization/initialization rather than capacity,
400-update validation sweeps (seed0, w724, same batch4096) compared normal vs
orthogonal init and lr {3e-4,6e-4,1e-3} (cosine to lr/10):

| config | val token/BPC | test token/BPC |
|---|---:|---:|
| normal lr3e-4 | 0.6115 / 1.7862 | 0.6179 / 1.7493 |
| normal lr6e-4 | 0.6144 / 1.7446 | 0.6257 / 1.6936 |
| orth lr3e-4 | 0.6162 / 1.7632 | 0.6257 / 1.7270 |
| orth lr6e-4 | 0.6305 / 1.6762 | 0.6420 / 1.6339 |
| **orth lr1e-3 (selected: lowest val BPB)** | **0.6293 / 1.6517** | **0.6406 / 1.6101** |

Orthogonal init improves every matched lr and prevents the 400-update collapse.
Full-epoch seeds0,1 with selected **orth + lr1e-3->1e-4**:

| variant | params | MAC | test token mean ± sd | test BPC mean ± sd | val token/BPC | wall s |
|---|---:|---:|---:|---:|---:|---:|
| **orth seq_sep_w724** | **1,048,352** | **14,175,920 (0.712x packed)** | **0.716492 ±0.001122** | **1.258395 ±0.004303** | **0.703674 / 1.267080** | **638.2** |
| packed ARC1024 EMA.995 ref | 1,048,576 | 19,922,944 | 0.713623 ±0.001381 | 1.266783 ±0.000500 | — | 723.8 |
| matched TF1024 ref | 1,048,112 | 19,965,504 | 0.716370 ±0.000432 | **1.226177 ±0.000333** | 0.702271 / 1.249248 | 366.8 |
| strong TF1024 lr2 ref | 1,572,584 | 29,942,784 | 0.711060 ±0.002417 | 1.255792 ±0.005443 | 0.698669 / 1.270703 | 407.9 |

Per-seed w724: seed0 `0.715698/1.255352`, seed1 `0.717285/1.261438`.

- **Positive derived result**: orth+lr1e-3 completely fixes normal-init collapse
  (mean test `0.5724/1.9718` → `0.7165/1.2584`) and w724 **beats packed
  ARC1024 EMA.995 on both token and BPC on both seeds** with matched params
  (1,048,352 vs1,048,576), **0.712x MAC**, and lower wall (638s vs724s,0.882x).
- Against GPT: w724 token mean edges matched TF (`0.716492` vs `0.716370`,
  seed split1/2) and beats strong TF on both seeds; BPC still loses to matched
  TF on both (+0.0322) and narrowly to strong TF (+0.0026) on both. Context8
  majority token0.725830 remains above. Wall is1.74x matched TF/1.56x strong TF.
- This is a derived sequential architecture result (not Original ARC),2 seeds,
  fresh20MiB slice; w1024 with orth init and larger data/frontier baselines
  remain next.

