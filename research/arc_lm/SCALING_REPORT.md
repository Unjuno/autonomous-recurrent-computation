# Scaling Report v1 (derived architecture; NOT Original ARC)

All runs seed0 unless noted; derived dense multi-matrix recurrence (K2_M2_I2 e_in=32 by default), 
2k steps / batch16 / seq64 / Adam cosine lr3e-3->3e-4 / EMA0.99. D>315 or scale s>1 are over the 0.1x target budget and are scaling diagnostics only.

## 1. Width scaling (K2 M2 I2, D=64..640)

| D | params | MAC/token | val_bpc | test_bpc | wall(s) | source |
|---:|---:|---:|---:|---:|---:|---|
| 64 | 35,136 | 26,624 | 3.1073 | 3.0388 | 67.8 | scaling_width_v1_D64.json |
| 128 | 78,208 | 69,632 | 2.7846 | 2.7015 | 56.4 | scaling_width_v1_D128.json |
| 192 | 137,664 | 129,024 | 2.6099 | 2.5105 | 60.1 | scaling_width_v1_D192.json |
| 256 | 213,504 | 204,800 | 2.5238 | 2.4251 | 63.1 | scaling_width_v1_D256.json |
| 315 | 297,933 | 289,170 | 2.4531 | 2.3535 | 77.7 | frontier_anchor |
| 384 | 414,336 | 405,504 | 2.4266 | 2.3204 | 79.1 | scaling_width_v1_D384.json |
| 480 | 607,968 | 599,040 | 2.3954 | 2.2813 | 99.0 | scaling_width_v1_D480.json |
| 640 | 1,012,608 | 1,003,520 | 2.3590 | 2.2532 | 121.4 | scaling_width_v1_D640.json |

Power-law fit (log10 MAC): val slope -0.472 bpc/decade (R2=0.922); test slope -0.498 (R2=0.922).
Power-law fit (log10 params): val slope -0.501 bpc/decade (R2=0.903).
Within target budget (D<=315): val slope -0.633 (R2=0.986).
Local val slopes: -0.773 bpc/decade (first step) -> -0.163 (last step), i.e. diminishing returns at fixed 2k steps.

## 2. Transformer reference scaling (L2, ff=2d, ctx64, AdamW lr1e-3 const, 2k)

| d | params | MAC/token | val_bpc | test_bpc | wall(s) |
|---:|---:|---:|---:|---:|---:|
| 48 | 65,920 | 61,440 | 3.5455 | 3.5117 | 36.3 |
| 64 | 104,192 | 98,304 | 3.3066 | 3.2504 | 30.8 |
| 96 | 205,312 | 196,608 | 3.0906 | 3.0297 | 34.2 |
| 128 | 339,200 | 327,680 | 2.9356 | 2.8700 | 32.2 |
| 192 | 705,280 | 688,128 | 2.7991 | 2.7157 | 31.3 |
| 256 | 1,202,432 | 1,179,648 | 2.7132 | 2.6291 | 40.9 |
| 384 | 2,589,952 | 2,555,904 | 2.6475 | 2.5597 | 41.1 |

TF power-law fit (log10 MAC): val slope -0.546 (R2=0.937); test slope -0.577 (R2=0.937).

## 3. Topology x compute-budget scaling (K=M=I, D=s*baseD; s=1.0 = target budget)

| scale s | K | D | params | MAC | val_bpc | test_bpc |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 1 | 206 | 110,418 | 101,764 | 2.7651 | 2.6854 |
| 0.5 | 2 | 158 | 104,038 | 95,432 | 2.6869 | 2.5904 |
| 0.5 | 3 | 133 | 99,952 | 91,371 | 2.7036 | 2.6076 |
| 0.5 | 4 | 118 | 98,246 | 89,680 | 2.7252 | 2.6291 |
| 0.75 | 1 | 309 | 193,230 | 184,473 | 2.6329 | 2.5402 |
| 0.75 | 2 | 236 | 188,044 | 179,360 | 2.5454 | 2.4409 |
| 0.75 | 3 | 200 | 186,248 | 177,600 | 2.5530 | 2.4518 |
| 0.75 | 4 | 176 | 183,216 | 174,592 | 2.5872 | 2.4782 |
| 1.0 | 1 | 412 | 297,260 | 288,400 | 2.5488 | 2.4445 |
| 1.0 | 2 | 315 | 297,933 | 289,170 | 2.4531 | 2.3535 |
| 1.0 | 3 | 266 | 297,590 | 288,876 | 2.4750 | 2.3615 |
| 1.0 | 4 | 235 | 297,263 | 288,580 | 2.5101 | 2.4034 |
| 1.5 | 1 | 618 | 568,974 | 559,908 | 2.4625 | 2.3565 |
| 1.5 | 2 | 472 | 590,424 | 581,504 | 2.3920 | 2.2798 |
| 1.5 | 3 | 399 | 601,362 | 592,515 | 2.4189 | 2.2985 |
| 1.5 | 4 | 352 | 605,792 | 596,992 | 2.4536 | 2.3465 |

Best K by val per scale: s=0.5: K2 (2.6869), s=0.75: K2 (2.5454), s=1.0: K2 (2.4531), s=1.5: K2 (2.3920)

## 4. Token/step scaling (K2_M2_D315)

| steps | tokens | val_bpc | test_bpc | wall(s) | source |
|---:|---:|---:|---:|---:|---|
| 1000 | 1,024,000 | 2.5958 | 2.5001 | 40.8 | scaling_tokens_v1_steps1000.json |
| 2000 | 2,048,000 | 2.4531 | 2.3535 | 77.7 | mm_frontier_v1_K2_M2_D315.json |
| 5000 | 5,120,000 | 2.3264 | 2.2219 | 165.3 | scaling_tokens_v1_steps5000.json |
| 10000 | 10,240,000 | 2.2597 | 2.1532 | 269.0 | mm_k2_validate_v1_D315_M2_I2_e32_10k_s0.json |
| 20000 | 20,480,000 | 2.2068 | 2.0931 | 463.9 | scaling_tokens_v1_steps20000.json |

Fit: val -0.295 bpc/decade tokens (R2=0.967); test -0.308 (R2=0.970).

## 5. Context-length scaling (K2_M2_D315 10k checkpoint, trained seq64)

| eval seq | val_bpc | test_bpc | wall(s) |
|---:|---:|---:|---:|
| 64 | 2.2757 | 2.1237 | 5.0 |
| 128 | 2.2640 | 2.0912 | 8.2 |
| 256 | 2.2125 | 2.1164 | 17.6 |
| 512 | 2.1915 | 2.0841 | 35.2 |
| 1024 | 2.2451 | 2.0544 | 67.0 |

seq1024 per-64-token chunk bpc (val): 2.2819, 2.2007, 2.1652, 2.2452, 2.2902, 2.3069, 2.2727, 2.2676, 2.3398, 2.2456, 2.2304, 2.2109, 2.2210, 2.1873, 2.1956, 2.2605
seq1024 per-64-token chunk bpc (test): 2.2188, 2.1327, 2.0868, 2.0860, 2.0546, 2.0409, 2.0116, 2.0859, 2.0510, 2.0499, 2.0215, 1.9954, 2.0379, 2.0226, 1.9755, 1.9990

Matched-window fair control (continuous vs reset64):
- seq512 val: continuous 2.2493 vs reset64 2.3206 (delta -0.0713), first64 diff 0.0
- seq512 test: continuous 2.1171 vs reset64 2.1889 (delta -0.0719), first64 diff 0.0
- seq1024 val: continuous 2.2114 vs reset64 2.2815 (delta -0.0702), first64 diff 0.0
- seq1024 test: continuous 2.1384 vs reset64 2.2149 (delta -0.0765), first64 diff 0.0

Limits: single seed, single dataset (enwik8 20MB bytes), short 2k steps except token-scaling points; over-budget D>315/s>1 points are diagnostics, not target claims; derived, NOT Original ARC.
