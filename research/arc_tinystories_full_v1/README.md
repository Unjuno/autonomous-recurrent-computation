# TinyStories full-epoch pure Original ARC vs matched & strong GPT Transformer (v1)

Scaled follow-up on a **real TinyStories corpus slice** (2MB prefix; train
1,792,000 windows, ~1.8x the prior TinyShakespeare context8 train windows
1,003,848). Fixed Original ARC
architecture (`arc/core.py` unchanged, text SHA256
`888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597`) trained
full-epoch through the verified PyTorch GPU backend
(`research/arc_language_scale_v1/arc_core_torch.py`, equivalence `<=1.3e-15`).

## Data (`tinystories_data.py`, `data_baselines.json`)

- Source: HuggingFace `roneneldan/TinyStories` `TinyStoriesV2-GPT4-valid.txt`
  (22,502,601 bytes; SHA256
  `6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d`), stored
  locally at `research/arc_lm/data/tinystories_v2_valid.txt` (gitignored).
  Fixed prefix **2,048,008 bytes**: train 1,792,008 -> **1,792,000 context8
  windows**, val/test 128,000 each -> 127,992 windows; deterministic 8192-window
  eval subsets.
- Vocabulary 16 = top15 train bytes + `<unk>` (81.3% train coverage). Input
  fixed 4-bit code per context token -> 32 bipolar coords. Target = next symbol.
- **Full epoch = all 1,792,000 train windows exactly once** via deterministic
  permutation without replacement, batch256 -> **7000 updates** (batch choices
  dividing 1,792,000: 64/128/256/512 -> 28000/14000/7000/3500 updates).
- Baselines: unigram test token acc **0.1958** (smoothed BPC 3.613);
  context8-majority on the full train split **0.6624** test token acc
  (90.1% test contexts seen; 306,377 contexts). These are strong non-neural
  references on simple predictable TinyStories text.

## Pilot (25% epoch, 1750 updates, width256, batch256, seed0) — design selection

`pilot_*` files. Same trained windows/params width256; MAC varies with horizon.

| pilot arm | output / prep / horizon | MAC/pred | test token acc | test BPC |
|---|---|---:|---:|---:|
| binary4, lr1e-3 | 4b / prep4 / h8 | 524,288 | 0.4716 | 2.732 |
| gray4, lr1e-3 | 4b / prep4 / h8 | 524,288 | 0.4949 | 2.667 |
| gray4, lr3e-3 | 4b / prep4 / h8 | 524,288 | 0.5114 | 2.560 |
| binary4 prep8, lr1e-3 | 4b / prep8 / h12 | 786,432 | 0.4893 | 2.665 |
| gray4 prep8, lr1e-3 | 4b / prep8 / h12 | 786,432 | 0.4994 | 2.617 |
| **ecc8, lr1e-3** | 8b RM(1,3) / prep4 / h12 | 786,432 | **0.5555** | **2.275** |
| **ecc8, lr3e-3** | 8b RM(1,3) / prep4 / h12 | 786,432 | **0.5674** | **2.176** |
| ecc8 prep8, lr3e-3 | 8b / prep8 / h16 | 1,048,576 | 0.5574 | 2.217 |
| onehot16, lr1e-3 | 16b / prep4 / h20 | 1,310,720 | 0.5186 | 2.519 |
| binary4 + trunc-cur 25% | 4b / prep4 / h8 | 524,288 | 0.4858 | 2.718 |
| gray4 + trunc-cur 25% | 4b / prep4 / h8 | 524,288 | 0.4906 | 2.676 |
| ecc8 + trunc-cur 25% | 8b / prep4 / h12 | 786,432 | 0.5525 | 2.271 |
| freq-first curriculum | 4b / prep4 / h8 | 524,288 | 0.1858 | 16.84 |

Pilot conclusions:
- **Output interface is the strongest lever:** Gray4 is a free improvement over
  binary4 (+2.3pt same MAC); 8-bit RM(1,3) code (`ecc8`, 16 codewords length8,
  min Hamming distance4) raises token acc 47.2->55.6 at 1.5x MAC and BPC
  2.73->2.28; `onehot16` is worse despite 2.5x MAC.
- **LR:** lr3e-3 improves ECC8 further to 56.7%/2.18; lr6e-3 collapses
  (0.225 token, preserved). lr3e-3 chosen.
- **Longer prep8** adds nothing for ECC8 at 1.33x extra MAC (55.74 vs 56.74 at
  lr3); kept prep4 (horizon12 already longer than prior h8).
- **Curriculum:** context truncation is slightly negative on ECC8/Gray;
  frequency-first ordering catastrophically fails (token 0.186, BPC 16.8) —
  negative results preserved.
- EMA(0.99) tracked in every main trajectory.

## Full-epoch main results (`arc_ts_arc_*`, `arc_ts_tf_*`)

Full epoch = 7000 updates × batch256 = 1,792,000 unique windows, seeds0-2
(strong ref seed0 only), width256 ARC, AdamW wd0.01 + cosine.

| model | params (ratio vs ARC) | MAC/pred (ratio) | test token acc mean+/-sd | test BPC mean+/-sd |
|---|---:|---:|---:|---:|
| ARC binary4 H8 baseline | 65,536 | 524,288 | 0.5476 +/- 0.0041 | 2.4176 +/- 0.0070 |
| ARC binary4 baseline EMA | 65,536 | 524,288 | 0.5505 +/- 0.0022 | 2.4056 +/- 0.0066 |
| **ARC ECC8 H12 improved** | 65,536 | 786,432 | **0.6001 +/- 0.0011** | **1.9999 +/- 0.0017** |
| **ARC ECC8 H12 EMA** | 65,536 | 786,432 | **0.6028 +/- 0.0027** | **1.9877 +/- 0.0069** |
| **TF_match_H12** (L12 padded, 5L d32 ff128) | 65,008 (0.992x) | 789,504 (1.004x) | **0.6361 +/- 0.0015** | **1.5929 +/- 0.0054** |
| **TF_strong_H12** (L12 padded, 6L d56 ff168, n=1) | 194,784 (2.972x) | 2,365,440 (3.008x) | **0.6475** | **1.5494** |

Key findings:

- **Improved ARC recipe** (ECC8 8-bit RM(1,3) output code, horizon12, prep4,
  lr3e-3, EMA0.99) beats full-epoch binary4 H8 baseline by **+5.25 token points
  and -0.418 BPC** (EMA +5.23/-0.418) at 1.5x inference MAC, same params,
  same full-epoch windows. Baseline EMA small: +0.28pt/-0.012 BPC
  (tok wins 2/3, BPC 3/3); improved EMA wins 3/3 both (+0.27pt/-0.012 BPC).
- **Matched GPT Transformer still wins** at same params (0.992x) / same
  inference MAC (1.004x) / same full data/updates: **TF 0.6361 / BPC1.5929 vs
  ARC-EMA 0.6028 / 1.9877** → ARC behind **-3.33 token points and +0.395 BPC**
  (raw behind -3.60pt/+0.407). Gap narrowed strongly vs prior TinyShakespeare
  context8 full-10k comparison (ARC0.408 vs TF0.485 = -7.6pt, BPC gap0.85), but
  ARC still loses on quality.
- **3x-budget strong Transformer (n=1)** reaches 0.6475 / 1.5494 (+4.73pt /
  -0.450 BPC vs ARC raw), so the stronger baseline also beats ARC.
- Non-neural context8 majority lookup on the full train epoch remains even
  higher on token accuracy (0.6624) than all neural models here (TF match
  0.6361, strong 0.6475, ARC 0.6001): the simple predictable TinyStories text
  makes exact-context memorization very strong; TF's BPC advantage (1.59 vs
  ARC2.00) shows calibrated probabilistic prediction.
- Pilot negatives preserved: onehot16 worse than ECC8 at higher MAC, prep8 adds
  little over ECC8 prep4 at higher MAC, lr6e-3 collapses ARC ECC8, context
  truncation slightly hurts, frequency-first ordering fails catastrophically.

## GPU inference speed (`speed_bench_ts.py`, `speed_bench_ts.json`)

Same RTX3080 Laptop GPU, FP32, deterministic test windows, median 50
synchronized reps after 5 warmups; e2e includes ARC encode+rollout(h12)+
8-bit nearest-decode or TF forward(padded L12)+argmax.

| batch | model | ARC ECC8 ms | TF/other ms | speedup |
|---:|---|---:|---:|---:|
| 512 | TF_match_H12 | 18.941 | 7.726 | **TF 2.45x faster** |
| 512 | TF_strong_H12 (3x, n1) | 18.941 | 8.746 | **TF 2.17x faster** |
| 512 | ARC binary4 H8 self-cost | 18.941 | 14.538 | bin4 1.30x faster than ECC8 |
| 1 | TF_match_H12 | 22.067 | 7.315 | **TF 3.02x faster** |
| 1 | TF_strong_H12 (3x, n1) | 22.067 | 8.783 | **TF 2.51x faster** |
| 1 | ARC binary4 H8 self-cost | 22.067 | 13.681 | bin4 1.61x faster than ECC8 |

ARC is slower than matched and 3x-budget Transformer in both batch regimes, and
the ECC8/H12 interface costs 1.30-1.61x latency over ARC binary4/H8. No ARC
speed advantage exists here; the docs' <=0.1x params/MAC and >=3x equal-quality
speed targets remain unmet.

## Verification

`verify_tinystories_full.py` checks data hash/epoch arithmetic, unigram and
context8-majority baselines, both ARC full-epoch arms, matched/strong TF arms,
full-epoch batch/update/window counts, accounting and budget ratios, pilot
positives/negatives, TF dominance, EMA, and GPU speed JSON/ratios.
**33/33 PASS** (also includes all 15 pilot summaries; full-epoch main matches data/accounting).

## Limits

TinyStories **2MB slice** (not all 22.5MB / ~2GB TinyStories); full epoch over
that fixed slice only. 16-symbol top15+`<unk>` alphabet; fixed 4-bit input and
fixed external output codebooks; width256 main; 3 seeds for main ARC/TF, strong
reference 1 seed. Token accuracy/BPC are on a small 16-symbol alphabet, not
byte-level or BPE language modeling. GPU training uses same RTX3080 for both;
no frontier-scale LM or frontier claim. Long-prep8 fails to improve enough to
justify its extra MAC; curriculum variants tested here are negative.
