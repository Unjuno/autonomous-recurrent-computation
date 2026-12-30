# Multi-epoch width768 exploration + validation-only learning-rule/output-code/width pilots

Scale beyond one pass over the 32MiB train split (33,554,432 windows): train
width768 sigma0.5 lr8e-4 for **2 full epochs** (67,108,864 window samples =
batch4096×16,384 updates) on the same real64MiB TinyStories train prefix, with
matched TF_match_H19_w768 and stronger1.5x TF_strong_H19_w768 retrained on the
same 2-epoch schedule. Before promotion, validation-only 1024-update pilots
on the same data test new fixed output codes (simplex31 H35, ecc8_simplex15
H27), learning rule (wd=0), and further width scaling (width1024 lr6e-4).
Fixed Original ARC (`arc/core.py` unchanged), exact fast phi backend, EMA
tracked. No frontier-scale LM available locally.

## Validation-only pilots (seed0, 1024 updates, 4.19M windows)

Baseline prior orth width768 simplex15 lr8e-4 wd0.01: val0.66577/1.49855,
test0.66187/1.49462.

| pilot | val token | val BPC | test token | test BPC | EMA.99 test tok / BPC |
|---|---:|---:|---:|---:|---:|
| baseline width768 simplex15 wd0.01 | 0.66577 | 1.49855 | 0.66187 | 1.49462 | 0.66150 / 1.48706 |
| output simplex31 H35 | 0.66467 | 1.48032 | 0.65894 | 1.49754 | 0.66211 / 1.48171 |
| output ecc8_simplex15 H27 | 0.66199 | 1.49604 | 0.65918 | 1.50657 | 0.66321 / 1.50091 |
| learning rule wd=0 | 0.66663 | 1.49661 | 0.66541 | 1.49560 | 0.66504 / 1.48981 |
| **width1024 lr6e-4** | **0.66760** | **1.47758** | **0.66760** | **1.48329** | **0.66907 / 1.47396** |

- New output codes mixed/negative: simplex31 H35 val BPC better but token
  lower and test BPC worse; ecc8_simplex15 H27 val token lower, test token+BPC
  worse.
- wd=0 improves validation both and test token (+0.35pt) but test/EMA BPC
  slightly worse -> validation-positive/mixed, not promoted.
- **width1024 lr6e-4 improves val+test token and BPC and EMA both** at
  params1,048,576/MAC19,922,944 (1.78x width768); positive width-scaling
  candidate recorded, not full-epoched here.

## Two-epoch full results

Full 2 epochs =33,554,432 windows ×2 =67,108,864 samples, batch4096×16,384
updates; width768 sigma0.5 lr8e-4, seed0; matched/strong TF retrained on same
2-epoch data.

| model (seed0, epochs2) | test token | test BPC | val token / BPC |
|---|---:|---:|---:|
| ARC768 lr8 raw | **0.7091** | 1.2585 | 0.7078 / 1.2799 |
| ARC768 lr8 EMA.99 | 0.7068 | 1.2486 | 0.7091 / 1.2714 |
| **ARC768 lr8 EMA.995** | **0.7074** | **1.2469** | 0.7084 / 1.2702 |
| **TF_match_H19_w768** | 0.7073 | **1.2414** | 0.7100 / 1.2505 |
| **TF_strong_H19_w768 (1.5x)** | **0.7117** | **1.2147** | 0.7122 / 1.2401 |

- **2 epochs improves ARC BPC substantially**: raw 1-epoch seed0
  0.7037/1.2872 -> 2-epoch 0.7091/1.2585 (+0.54pt/-0.0287 BPC); EMA.995
  0.7074/1.2776 -> 0.7074/1.2469 (token same, BPC -0.0307).
- **But matched TF benefits more**: TF seed0 1-epoch 0.6974/1.2783 ->
  2-epoch 0.7073/1.2414 (+0.99pt/-0.0369 BPC). At 2 epochs ARC raw wins token
  but loses BPC; ARC EMA.995 token essentially tied (+0.012pt) and loses BPC
  by +0.0055 (matched TF now BPC-ahead, unlike 1-epoch).
- **Strong1.5x TF 2-epoch** 0.7117/1.2147 wins both token and BPC
  (vs ARC EMA.995 +0.43pt / -0.0322 BPC).
- 2-epoch trained-weight GPU speed: batch1 TF match/strong 8.42x/8.41x
  faster; batch512 1.48x/1.40x faster.

## Verification

`verify_multiepoch.py`: **19/19 PASS** (core hash, fast backend equiv, data/
baselines, all4 pilot protocols and positive/negative/mixed assertions,
2-epoch ARC/TF match/TF strong protocol/accounting/summary/curves, ARC 1→2
epoch improvement, matched TF token/BPC split, strong win, scaling TF>ARC,
speed JSON/ratios). Fast backend PASS. All prior verifiers and all-work pass.

## Limits

Same64MiB prefix/32MiB train split; 2-epoch n=1 for ARC/TF; pilots seed0 1024
updates; width1024 positive pilot not full-epoched; no frontier-scale LM
locally.

## Limits

Same64MiB prefix/32MiB train split; 2-epoch n=1 for ARC/TF (compute ~26min
ARC/15min match/16min strong); pilots seed0 1024 updates; no frontier-scale
LM locally.
