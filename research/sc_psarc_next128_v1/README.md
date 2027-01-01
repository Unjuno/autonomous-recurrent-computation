# PS-ARC periodic autonomous matrices on fresh next128 20MiB

Study `sc_psarc_next128_v1` (2027-01-01). Derived sequential architecture, **not
Original ARC**: fixed `arc/core.py`, fixed phi, fixed pre-state input map `B`,
fixed simplex15 codebook/readout coordinates, dense role-separated weights:

- ingestion (8 context tokens): `h = phi((h + B x_t) W_in^T)`
- autonomous (prep4 + 15 readout steps): `h = phi(h W_auto[(t-CTX) % K]^T)`

`K=1` is the prior separate-W variant; `K=2/3` cycle multiple dense compute
matrices (same MAC at fixed width, parameters scale `(1+K) N^2`). Orthogonal QR
init (`spectral norm 1`); AdamW wd0.01, cosine lr to lr/10, clip1.0, batch4096.
Data/split/baselines are the fresh next128 20MiB split used in
`research/sc_seq_next128_v1/` (train20,971,520 windows, 5120 updates full
epoch; val/test32MiB each, eval8192). No test-set selection.

## Screen: validation lr sweep, seed0, 400 updates (`verify_psarc_next128_screen.py`)

| variant | width/K | params | MAC/pred | lr | val token/BPC | test token/BPC |
|---|---|---:|---:|---:|---:|---:|
| psarc_k1_w724 | 724/1 | 1,048,352 | 14,175,920 (0.712x packed) | 1e-3 | 0.629272 / 1.651702 | 0.640625 / 1.610055 |
| psarc_k2_w591 | 591/2 | 1,047,843 | 9,449,499 (0.474x) | 1e-3 | 0.332641 / 3.154723 | 0.334961 / 3.133292 |
| psarc_k2_w591 | 591/2 | 1,047,843 | 9,449,499 (0.474x) | 6e-4 | 0.633057 / 1.652087 | 0.649902 / 1.620803 |
| psarc_k2_w724 | 724/2 | 1,572,528 | 14,175,920 (0.712x) | 1e-3 | 0.639404 / 1.600490 | 0.652710 / 1.566809 |
| psarc_k3_w512 | 512/3 | 1,048,576 | 7,094,272 (0.356x) | 1e-3 | **0.642822 / 1.610439** | **0.651855 / 1.568849** |
| psarc_k3_w512 | 512/3 | 1,048,576 | 7,094,272 (0.356x) | 6e-4 | 0.634033 / 1.647796 | 0.644897 / 1.605782 |
| psarc_k3_w724 | 724/3 | 2,096,704 | 14,175,920 (0.712x) | 1e-3 | 0.639526 / 1.595535 | 0.651367 / 1.556004 |
| psarc_k3_w724 | 724/3 | 2,096,704 | 14,175,920 (0.712x) | 6e-4 | 0.643188 / 1.602519 | 0.656372 / 1.553272 |

- `K=1 w724` reproduces the prior orth sweep exactly (script equivalence).
- Periodic `K=2/3` improves validation token and BPC over K1 on every matched
  lr/width tested. `K=3 w512` matches packed ARC1024 parameters (1,048,576)
  at 0.356x packed MAC and beats K1 w724 on both validation metrics; 400-update
  test `0.651855/1.568849` is also above K1 `0.640625/1.610055`.
- `K=2 w591` (matched params, 0.474x MAC) collapses at lr1e-3 but recovers at
  lr6e-4 -> width/lr stability still matters at smaller widths.
- Validation-only post-hoc temperature calibration of the fixed-distance
  decoder selected `tau=1.0` for all 10 screened models and changed no test BPC
  (no calibration gain at 400 updates). Reported BPC remains raw fixed-sigma BPC.
- All screening numbers are 400 updates (8% of epoch), single seed, validation
  selection only; full-epoch paired seeds required before claims.

## Screen 2: more periodic phases and fixed injection scale (`verify_psarc_next128_screen2.py`)

400 updates, seed0, orth init, fresh next128, `inject_scale` multiplies the fixed
`B` buffer (no extra parameters or MAC). Calibration tau remained 1.0 for all runs.

| variant | width/K | params | MAC/pred | lr | inject | val token/BPC | test token/BPC |
|---|---|---:|---:|---:|---:|---:|---:|
| psarc_k4_w458 | 458/4 | 1,048,820 | 5,678,284 (0.285x) | 1e-3 | 1.0 | 0.6414 / 1.6052 | 0.6523 / 1.5648 |
| psarc_k4_w512 | 512/4 | 1,310,720 | 7,094,272 (0.356x) | 1e-3 | 1.0 | 0.6427 / 1.5871 | 0.6553 / 1.5563 |
| psarc_k6_w387 | 387/6 | 1,048,383 | 4,056,147 (0.204x) | 1e-3 | 1.0 | 0.6461 / 1.5932 | 0.6530 / 1.5605 |
| psarc_k3_w512 | 512/3 | 1,048,576 | 7,094,272 (0.356x) | 1e-3 | 0.5 | 0.6295 / 1.6565 | 0.6396 / 1.6195 |
| **psarc_k3_w512** | 512/3 | 1,048,576 | 7,094,272 (0.356x) | 1e-3 | **2.0** | **0.6537 / 1.5747** | **0.6558 / 1.5384** |

- More phases improve validation BPC at matched params: K6 w387
  (1,048,383 params, 0.204x packed MAC) beats K3 w512 on val token+BPC;
  K4 w458 (1,048,820 params, 0.285x MAC) beats K3 val BPC.
- Larger fixed injection scale helps strongly at 400 updates: beta2.0 improves
  K3 w512 val token +1.09pt / BPC -0.0357 and test +0.39pt / -0.0304;
  beta0.5 worsens both. Only beta2.0 is screened here (higher beta pending).
- All screen numbers are 400 updates single seed; full-epoch confirmation needed.

## Screen 3: higher injection beta and K4/K6/K8 with beta2 (`verify_psarc_next128_screen3.py`)

400 updates, seed0, orth init, lr1e-3 unless noted. All temperature tau=1.0.

| variant | width/K | params | MAC/pred | inject | val token/BPC | test token/BPC |
|---|---|---:|---:|---:|---:|---:|
| psarc_k3_w512 | 512/3 | 1,048,576 | 7,094,272 | 2.5 | 0.6497 / 1.5674 | 0.6588 / 1.5239 |
| psarc_k3_w512 | 512/3 | 1,048,576 | 7,094,272 | 3.0 | 0.6490 / 1.5586 | 0.6615 / 1.5175 |
| psarc_k3_w512 | 512/3 | 1,048,576 | 7,094,272 | **4.0** | **0.6511 / 1.5509** | **0.6635 / 1.5102** |
| psarc_k3_w512 | 512/3 | 1,048,576 | 7,094,272 | 2.0 (lr6e-4) | 0.6421 / 1.6056 | 0.6538 / 1.5596 |
| psarc_k4_w458 | 458/4 | 1,048,820 | 5,678,284 | 2.0 | 0.6525 / 1.5552 | 0.6559 / 1.5383 |
| psarc_k6_w387 | 387/6 | 1,048,383 | 4,056,147 | 2.0 | 0.6497 / 1.5602 | 0.6572 / 1.5274 |
| psarc_k8_w341 | 341/8 | 1,046,529 | 3,150,499 (0.158x) | 2.0 | 0.6486 / 1.5701 | 0.6597 / 1.5226 |
| psarc_k6_w387 | 387/6 | 1,048,383 | 4,056,147 | 2.0 (lr6e-4) | 0.6409 / 1.5963 | 0.6533 / 1.5664 |
| psarc_k8_w341 | 341/8 | 1,046,529 | 3,150,499 | 2.0 (lr6e-4) | 0.6388 / 1.6104 | 0.6490 / 1.5725 |

- Higher fixed injection beta keeps lowering K3 w512 validation BPC through
  beta4.0 (`1.5747` at2.0 -> `1.5509` at4.0) and test BPC (`1.5384` -> `1.5102`).
- K4/K6/K8 at beta2 all improve over K3 beta2; K4 w458 has lowest val BPC,
  K8 w341 achieves 0.158x packed MAC at matched params.
- lr1e-3 remains clearly better than lr6e-4 for these beta2 variants.

## Screen 4: beta5-12 peak and K4/K6/K8 at beta4/6 (`verify_psarc_next128_screen4.py`)

400 updates, seed0, orth init, lr1e-3, all tau=1.0.

| variant | width/K | params | MAC/pred | inject | val token/BPC | test token/BPC |
|---|---|---:|---:|---:|---:|---:|
| psarc_k3_w512 | 512/3 | 1,048,576 | 7,094,272 | 5.0 | 0.6515 / 1.5522 | 0.6642 / 1.5171 |
| psarc_k3_w512 | 512/3 | 1,048,576 | 7,094,272 | 6.0 | 0.6498 / 1.5460 | 0.6580 / 1.5150 |
| psarc_k3_w512 | 512/3 | 1,048,576 | 7,094,272 | **8.0** | **0.6521 / 1.5382** | **0.6628 / 1.5074** |
| psarc_k3_w512 | 512/3 | 1,048,576 | 7,094,272 | 12.0 | 0.6445 / 1.5557 | 0.6594 / 1.5213 |
| psarc_k4_w458 | 458/4 | 1,048,820 | 5,678,284 | 4.0 | 0.6484 / 1.5447 | 0.6610 / 1.5141 |
| psarc_k6_w387 | 387/6 | 1,048,383 | 4,056,147 | 4.0 | 0.6526 / 1.5404 | 0.6642 / 1.5109 |
| psarc_k8_w341 | 341/8 | 1,046,529 | 3,150,499 | 4.0 | 0.6466 / 1.5540 | 0.6622 / 1.5216 |
| psarc_k4_w458 | 458/4 | 1,048,820 | 5,678,284 | 6.0 | 0.6456 / 1.5465 | 0.6593 / 1.5109 |
| **psarc_k6_w387** | **387/6** | **1,048,383** | **4,056,147 (0.204x)** | **6.0** | **0.6566 / 1.5377** | **0.6635 / 1.5030** |
| psarc_k8_w341 | 341/8 | 1,046,529 | 3,150,499 | 6.0 | 0.6464 / 1.5532 | 0.6606 / 1.5293 |

- K3 beta is nonmonotonic with validation minimum at beta8 (1.5382), worse
  at beta12 (1.5557).
- **K6 w387 beta6 is the best validation candidate**: val `0.6566/1.5377`
  beats K4/K8 and K3 beta8 on both val token and BPC; test `0.6635/1.5030`
  has the best screen test BPC at matched params and 0.204x packed MAC.

## Screen 5: K6 w387 beta refinement (`verify_psarc_next128_screen5.py`)

400 updates, seed0, orth init, lr1e-3, all tau=1.0.

| variant | inject | val token/BPC | test token/BPC |
|---|---:|---:|---:|
| psarc_k6_w387 | 5.0 | 0.6501 / 1.5455 | 0.6649 / 1.5068 |
| **psarc_k6_w387** | **7.0** | **0.6525 / 1.5348** | **0.6619 / 1.5047** |
| psarc_k6_w387 | 8.0 | 0.6497 / 1.5433 | 0.6626 / 1.5135 |
| psarc_k6_w387 | 10.0 | 0.6484 / 1.5483 | 0.6537 / 1.5277 |

- Validation minimum is **beta7**: val `0.652466/1.534842`, test
  `0.661865/1.504729`; beats beta5/8/10 and prior beta2/4/6. Also beats K3
  beta8 val `0.652100/1.538212` on both val metrics.
- Selected full-epoch config: K6 w387, beta7, orth, lr1e-3->1e-4, seeds0/1.

## Full-epoch result: K6 w387 beta7 (`verify_psarc_next128_full_k6w387_b7.py`)

Full epoch seeds0,1 with validation-selected orth+beta7+lr1e-3->1e-4
(`full_k6w387_b7`):

| model | params | MAC/pred | test token mean ± sd | test BPC mean ± sd | val token/BPC | wall s |
|---|---:|---:|---:|---:|---:|---:|
| **PS-ARC K6 w387 beta7** | **1,048,383** | **4,056,147 (0.204x packed)** | **0.715820 ± 0.000863** | **1.235219 ± 0.000080** | **0.705017 / 1.248870** | **406.4** |
| packed ARC1024 EMA.995 | 1,048,576 | 19,922,944 | 0.713623 ± 0.001381 | 1.266783 ± 0.000500 | — | 723.8 |
| matched TF1024 | 1,048,112 | 19,965,504 | **0.716370 ± 0.000432** | **1.226177 ± 0.000333** | 0.702271 / 1.249248 | 366.8 |
| strong TF1024 lr2 | 1,572,584 | 29,942,784 | 0.711060 ± 0.002417 | 1.255792 ± 0.005443 | 0.698669 / 1.270703 | 407.9 |
| orth k1_w724 | 1,048,352 | 14,175,920 | 0.716492 ± 0.001122 | 1.258395 ± 0.004303 | 0.703674 / 1.267080 | 638.2 |
| orth k1_w1024 | 2,097,152 | 28,344,320 | 0.716064 ± 0.000173 | 1.235338 ± 0.002774 | 0.705322 / 1.259731 | 1019.2 |
| PS-ARC K3 w512 beta1 | 1,048,576 | 7,094,272 | 0.714294 ± 0.000604 | 1.245144 ± 0.001581 | 0.702820 / 1.266212 | 411.1 |

Per-seed K6 w387 beta7: seed0 `0.715210/1.235276`, seed1 `0.716431/1.235162`.
Tau remained 1.0; temperature calibration changed no test BPC.

- **Beats packed ARC1024 EMA.995 on both metrics on both seeds** at matched
  parameter count (1,048,383 vs1,048,576) with **0.204x MAC** and wall
  406.4s vs723.8s (0.561x). Beats strong TF1024 on both metrics on both seeds
  with 0.667x params, 0.135x MAC, wall~0.996x.
- Vs matched TF1024: token mean loses narrowly (`0.715820` vs `0.716370`;
  seed0 loses, seed1 wins -> 1/2 split); test BPC loses both seeds (mean
  +0.00904; seed0 `1.235276`, seed1 `1.235162`). **Validation** beats matched
  TF on both metrics (`0.705017/1.248870` vs `0.702271/1.249248`), indicating
  test/val gap rather than pure capacity ceiling; context8-majority token
  `0.725830` remains above. Wall is 1.108x matched TF despite 0.204x analytic
  MAC (Python sequential loop still limits speed).
- Vs earlier derived variants: beats K3 w512 beta1 on both token and BPC
  (+0.00153/-0.00992) at same ~params, MAC0.572x and ~same wall; matches K1
  w1024 BPC (-0.00012) with half params, 0.143x MAC and 0.399x wall; vs K1 w724
  BPC -0.02318 at token -0.00067, MAC0.286x and wall0.637x.
- Derived sequential PS-ARC result, not Original ARC, 2 seeds, fresh20MiB
  slice; no frontier LM comparison. Larger data/multi-seed and speed
  implementation remain.

## Full-epoch EMA result: K6 w387 beta7 (`verify_psarc_next128_full_k6w387_b7_ema.py`)

Same full-epoch seeds0,1 and protocol (`full_k6w387_b7_ema`), adding weight
EMA evaluated at `.99/.995/.999`; raw weights remained bitwise identical to the
prior run. Validation-only selection chose `.995` (lowest validation BPC).

| weights | val token/BPC | test token ± sd | test BPC ± sd |
|---|---:|---:|---:|
| raw | 0.705017 / 1.248870 | 0.715820 ± 0.000863 | 1.235219 ± 0.000080 |
| EMA .99 | 0.706726 / 1.240232 | 0.717590 ± 0.002331 | 1.224528 ± 0.000787 |
| **EMA .995 (selected)** | **0.706055 / 1.239497** | **0.717957 ± 0.001813** | **1.223664 ± 0.000478** |
| EMA .999 | 0.705017 / 1.248296 | 0.715698 / 1.232781 | (mixed/negative decay) |

Per-seed EMA .995: seed0 `0.716675/1.223326`, seed1 `0.719238/1.224002`.
All tau=1.0; temperature calibration changed no BPC. Wall 386.7s (1.054x
matched TF).

- **EMA .995 now beats matched TF1024 on both reported test metrics in mean**:
  token `0.717957` vs `0.716370` (+0.001586; seed0 exact tie `0.716675`, seed1
  win `0.719238` vs `0.716064`), test BPC `1.223664` vs `1.226177` (-0.002513;
  wins both seeds vs `1.225941/1.226412`). Matched TF params1,048,112 / MAC
  19,965,504; PS-ARC params1,048,383 / MAC4,056,147=0.204x / wall1.054x.
- Still beats packed ARC1024 EMA.995 and strong TF1024 on both metrics both
  seeds. Context8-majority token `0.725830` remains above; EMA .999 is worse
  than .995 (mixed negative), so decay choice matters and is validation-selected.
- Derived PS-ARC, not Original ARC; 2 seeds on fresh20MiB slice, no frontier LM
  comparison and no speed win yet (analytic MAC0.204x but wall1.054x matched TF).

## Full-epoch 4-seed replication: K6 w387 beta7 EMA
(`verify_psarc_next128_full_k6w387_b7_ema_s23.py`)

Seeds2,3 were run with the identical full-epoch protocol and `.99/.995/.999`
EMA evaluation. Validation selection on their mean again chose `.995`
(val BPC `1.244054` vs `.99` `1.244974` and `.999` `1.251867`); all tau=1.0
with no calibration BPC change.

| seed | raw test token/BPC | EMA .99 test token/BPC | EMA .995 val token/BPC | EMA .995 test token/BPC | wall s |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.715210 / 1.235276 | 0.715942 / 1.223972 | 0.706543 / 1.238866 | 0.716675 / 1.223326 | 392.8 |
| 1 | 0.716431 / 1.235162 | 0.719238 / 1.225085 | 0.705566 / 1.240127 | 0.719238 / 1.224002 | 380.5 |
| 2 | 0.711792 / 1.247349 | 0.715698 / 1.233524 | 0.706787 / 1.245900 | 0.716187 / 1.232599 | 373.2 |
| 3 | 0.715820 / 1.226254 | 0.715942 / 1.220027 | 0.707031 / 1.242208 | 0.717285 / 1.220020 | 377.2 |

Seeds0/1 wall mean 386.7s; seeds2/3 mean 375.2s. Combined 4-seed EMA .995
mean (n=4): **test token
`0.717346 ± 0.001339`, test BPC `1.224987 ± 0.005365`**, val token/BPC
`0.706482 / 1.241775`, wall mean `380.9s`.

- The 4-seed mean beats matched TF1024 (`0.716370 ± 0.000432`,
  `1.226177 ± 0.000333`) on both test metrics, at matched params
  (1,048,383 vs1,048,112) and 0.204x MAC, but the paired evidence is mixed:
  test BPC wins 3/4 seeds (seed2 loses by +0.00642), token wins 2/4, ties
  seed0's matched TF seed0 exactly, and loses seed2 by -0.00018. Seeds0/1
  matched TF are same-seed comparisons; matched TF has only 2 seeds, so seeds
  2/3 are compared against the two-seed TF mean, not a same-seed baseline.
- Validation mean `0.706482 / 1.241775` remains ahead of matched TF
  validation `0.702271 / 1.249248` on both metrics.
- EMA .995 still beats `.99` and `.999` on combined validation and test mean
  BPC/token; `.999` remains mixed/worse. Context8-majority test token
  `0.725830` remains above the 4-seed PS-ARC mean, wall time is still 1.039x
  matched TF despite 0.204x analytic MAC, and only the fresh20MiB slice was
  used. This is a derived variant, not Original ARC; no frontier LM claim.

## Full-epoch result: K=3 w512 (`verify_psarc_next128_full_k3w512.py`)

Full epoch seeds0,1 with validation-selected orth+lr1e-3->1e-4 (`full_k3w512`):

| model | params | MAC/pred | test token mean ± sd | test BPC mean ± sd | val token/BPC | wall s |
|---|---:|---:|---:|---:|---:|---:|
| **PS-ARC k3_w512** | **1,048,576** | **7,094,272 (0.356x packed)** | **0.714294 ± 0.000604** | **1.245144 ± 0.001581** | 0.702820 / 1.266212 | **411.1** |
| packed ARC1024 EMA.995 | 1,048,576 | 19,922,944 | 0.713623 ± 0.001381 | 1.266783 ± 0.000500 | — | 723.8 |
| matched TF1024 | 1,048,112 | 19,965,504 | 0.716370 ± 0.000432 | 1.226177 ± 0.000333 | 0.702271 / 1.249248 | 366.8 |
| strong TF1024 lr2 | 1,572,584 | 29,942,784 | 0.711060 ± 0.002417 | 1.255792 ± 0.005443 | 0.698669 / 1.270703 | 407.9 |
| orth k1_w724 | 1,048,352 | 14,175,920 | 0.716492 ± 0.001122 | 1.258395 ± 0.004303 | 0.703674 / 1.267080 | 638.2 |
| orth k1_w1024 | 2,097,152 | 28,344,320 | 0.716064 ± 0.000173 | 1.235338 ± 0.002774 | 0.705322 / 1.259731 | 1019.2 |

Per-seed k3_w512: seed0 `0.714722/1.244025`, seed1 `0.713867/1.246262`.

- **Matched-parameter positive**: at the same parameter count as packed ARC1024
  (1,048,576), K3 w512 beats packed ARC1024 on BPC on both seeds and on mean
  token (`+0.00067`; seed split1/2) with **0.356x MAC** and lower wall
  (411s vs724s, 0.568x). Versus strong TF1024 it wins both metrics on both
  seeds with 0.667x params, 0.237x MAC, similar wall.
- Still loses matched TF1024 on token (both seeds, mean -0.00208) and BPC
  (both seeds, mean +0.01917); context8-majority `0.725830` remains above.
  Wall411s is 1.12x matched TF despite 0.356x analytic MAC -> Python sequential
  loop/launch overhead still erodes speed.
- Versus K1: K3 w512 stays at matched params but improves BPC (-0.0133) at
  slightly lower token (-0.0022) and ~0.64x wall/0.5x MAC relative to k1_w724;
  compared to k1_w1024 it uses half params/quarter MAC, BPC +0.0098 but wall
  0.403x. Validation-selected post-hoc temperature remained tau=1.0 with no
  BPC change.
