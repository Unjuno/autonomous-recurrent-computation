# Low-added-MAC nonpolynomial rescue: curriculum and horizon tradeoff (v1)

Frozen Original ARC (`arc/core.py` unchanged, text SHA256
`888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597`). Follow-up
to `arc_nonpoly_rescue_v1`: tests ways to rescue the nonpolynomial family
(outputs sin/abs/rational at times 1,3,5, h6) while minimizing added inference
MAC and/or training updates. Fixed data seed 9700, fresh model seeds 9701-9704,
widths 112/224, batch32 FP64, AdamW wd0.01 + cosine lr3e-3->3e-4, clip1.

## Arms (`nonpoly_curriculum_pilot.py`)

- `baseline_h6`: full nonpoly h6 times [1,3,5], 6000 updates.
- `pretrain_sin_1000` / `pretrain_sin_2000`: first 1000/2000 updates train only
  output0 sin at time1, then full nonpoly (same h6 inference MAC, same 6000 updates).
- `sin_weight3`: full nonpoly with loss weight 3 on sin (same inference MAC and updates).
- `full_h6_12k`: full nonpoly h6 for 12000 updates (same inference MAC, 2x training updates).
- `h8`: full nonpoly horizon8 times [2,5,7] (1.333x inference MAC).
- `h10`: full nonpoly horizon10 times [3,6,9] (1.667x inference MAC).
- Each trajectory also evaluates EMA(0.99) weights at zero added inference cost.

## Results (`arc_nonpoly_curriculum_v1_*`)

Medians are max-over-3-outputs test NMSE; pass is <=0.01 over 4 seeds.

| arm | width | raw med (pass) | ema099 med (pass, wins vs raw) | inference MAC | training updates |
|---|---:|---:|---:|---:|---:|
| baseline_h6 | 112 | 0.01136 (1/4) | 0.01135 (1/4, 2/4) | 1.0x | 1.0x |
| baseline_h6 | 224 | 0.01326 (0/4) | 0.01324 (0/4, 2/4) | 1.0x | 1.0x |
| pretrain_sin_1000 | 112 | 0.01076 (2/4) | 0.01078 (2/4, 1/4) | 1.0x | 1.0x |
| pretrain_sin_1000 | 224 | 0.01263 (1/4) | 0.01257 (1/4, 1/4) | 1.0x | 1.0x |
| pretrain_sin_2000 | 112 | 0.00952 (2/4) | 0.00905 (2/4, 3/4) | 1.0x | 1.0x |
| pretrain_sin_2000 | 224 | 0.00896 (2/4) | 0.00802 (2/4, 3/4) | 1.0x | 1.0x |
| **sin_weight3** | 112 | **0.00813 (4/4)** | **0.00799 (4/4, 3/4)** | **1.0x** | **1.0x** |
| **sin_weight3** | 224 | **0.00784 (4/4)** | **0.00769 (4/4, 2/4)** | **1.0x** | **1.0x** |
| **full_h6_12k** | 112 | **0.00709 (4/4)** | **0.00703 (4/4, 3/4)** | 1.0x | 2.0x |
| **full_h6_12k** | 224 | **0.00864 (4/4)** | **0.00859 (4/4, 3/4)** | 1.0x | 2.0x |
| **h8** | 112 | **0.00291 (4/4)** | **0.00294 (4/4, 2/4)** | 1.333x | 1.0x |
| **h8** | 224 | **0.00500 (4/4)** | **0.00499 (4/4, 2/4)** | 1.333x | 1.0x |
| **h10** | 112 | **0.000677 (4/4)** | **0.000570 (4/4, 4/4)** | 1.667x | 1.0x |
| **h10** | 224 | **0.000914 (4/4)** | **0.000609 (4/4, 4/4)** | 1.667x | 1.0x |

Findings and cost tradeoffs:

- **Zero-additional-MAC rescue exists:** simply weighting the sin output 3x
  (`sin_weight3`) makes all 4 seeds pass at both widths with the same h6
  inference MAC and same 6000 updates. Median is near the 0.01 threshold
  (0.0077-0.0080), so it is a borderline but reproducible all-seed rescue; no
  inference penalty.
- **Training-only rescue:** doubling h6 updates (`full_h6_12k`) also passes 4/4
  at both widths with unchanged inference MAC (0.0070-0.0086 median), paying 2x
  training updates instead of 1.67-2x inference MAC.
- **Horizon Pareto:** h8 (1.33x MAC) passes 4/4 at both widths with median
  0.0029/0.0050; h10 (1.67x MAC) passes 4/4 with median 0.00068/0.00091 and
  EMA gives 4/4 paired wins at both widths. Compared with h12 in the earlier
  rescue (~0.0007/0.0005), h10 gives similar order accuracy at 1.67x vs 2x MAC.
- **Negative preserved:** naive sin-only pretraining is only partially helpful
  (2/4 at best), and baseline h6 remains mostly failing; EMA alone on baseline
  h6 does not rescue it (same pass count).
- All arms remain fixed Original ARC; only training loss weighting / update
  budget / horizon-output placement changes.

## Verification

`verify_nonpoly_curriculum.py`: **11/11 PASS** (core hash, 56-run matrix,
protocol/accounting/per-output consistency, summary consistency, pass/wins/
cost-ratio checks, baseline negative preserved).
