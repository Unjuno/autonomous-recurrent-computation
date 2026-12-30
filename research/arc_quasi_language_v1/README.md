# Pure Original ARC quasi-language pilot vs matched GPT-style Transformer (v1)

**Status: negative for ARC.** On a 16-symbol TinyShakespeare next-symbol task,
matched causal Transformer baselines clearly beat fixed Original ARC at
matched parameters, analytic MAC/prediction, data windows, and updates. This
is a small quasi-language pilot, not a literal TinyStories checkpoint sweep,
but it closes the gap of comparing pure `arc/core.py` on a text task against a
strong Transformer-style baseline with full budget/speed accounting.

## Task and interface (`language_data.py`, `language_baselines.json`)

- Corpus: `research/arc_lm/data/tinyshakespeare.txt` (1,115,394 chars);
  contiguous split 90/5/5 (train 1,003,856 / val 55,769 / test 55,769 chars;
  windows shift by one, context 4). Evaluation uses deterministic 8192-window
  subsets (`N_EVAL=8192`) from val/test.
- Vocabulary 16: 15 most frequent train characters + `<unk>` (id 15; 23.6% of
  train chars, top15 cover 76.4%). Target = next symbol from context 4.
- Pure Original ARC (`arc/core.py` unchanged; fixed activation/readout, one
  dense W, one-shot input). Fixed **external** bit interface (not trainable, not
  part of W): each token maps to a fixed 4-bit binary code; context4 gives 16
  bipolar bits in initial coords 0..15 (rest zero); 4 output bits read at
  update columns 0..3 (horizon4). Nearest-code decoding. No learned embedding,
  output head, injection, or token feedback.
- Training: pure ARC optimizes Gaussian-codebook NLL (`sigma2=0.5`) over the
  fixed 16×4 codebook with exact BPTT through frozen dynamics; AdamW wd=0.01 +
  cosine lr 3e-3->3e-4, clip1, batch32, FP64 CPU, 6000 updates, seeds 0-2.
  External codebook metadata is tiny but is part of the inference interface;
  speed bench includes encode+forward+decode.
- Baselines (same split/task):
  - unigram: test token acc 0.2572, smoothed BPC 3.570.
  - context-4 majority lookup trained on all 1.003M train windows: **0.5190 test
    token acc**; trained on the same 192,000 sampled windows as one 6000×32 run
    (`context4_majority_matched_192k_seed0`): **0.5032 test token acc**
    (10,201 contexts seen).
  - Transformer: GPT-style causal decoder (token+position embedding, pre-LN
    causal self-attention, GELU MLP, final LN, untied head), CUDA-graph trainer,
    same batch streams (seed+1), 6000 updates, batch32, AdamW wd0.01 + cosine
    lr3e-3->3e-4, cross-entropy.

## Matched-budget Transformer accounting and results

| model | d / heads / layers / ff | params (ratio) | MAC/pred (ratio) | test token acc mean +/- sd | test BPC mean +/- sd |
|---|---|---:|---:|---:|---:|
| ARC N64 (raw) | width64 | 4,096 | 16,384 | 0.2631 +/- 0.0085 | 3.3853 +/- 0.0035 |
| **TF_match_N64** | 10 / 2 / 3 / 40 | 4,386 (1.071x) | 16,000 (0.977x) | **0.4288 +/- 0.0035** | **2.5223 +/- 0.0121** |
| ARC N128 (raw) | width128 | 16,384 | 65,536 | 0.2551 +/- 0.0103 | 3.3735 +/- 0.0022 |
| **TF_match_N128** | 18 / 2 / 4 / 72 | 17,188 (1.049x) | 65,664 (1.002x) | **0.4541 +/- 0.0004** | **2.3723 +/- 0.0079** |
| ARC N256 (raw) | width256 | 65,536 | 262,144 | 0.2439 +/- 0.0141 | 3.4336 +/- 0.0355 |
| **TF_match_N256** | 36 / 4 / 6 / 72 | 65,968 (1.007x) | 258,048 (0.984x) | **0.4712 +/- 0.0047** | **2.2776 +/- 0.0071** |
| TF_strong_d64L4 (ref) | 64 / 4 / 4 / 256 | 202,384 (3.09x ARC256) | 798,720 (3.05x) | 0.4617 +/- 0.0049 | 2.3207 +/- 0.0108 |

- Each matched pair has same updates/batch/data pipeline, params within 7.1%,
  MAC/prediction within 2.4%. **Transformer beats ARC by +16.6 to +22.7 token
  accuracy points and -0.86 to -1.16 BPC** at all three budgets (all TF seeds
  exceed all ARC seeds on token accuracy).
- The larger 3.1x-budget strong reference trained for the same 6000 updates
  does **not** beat matched TF_N256 (0.4617 vs 0.4712 token; 2.321 vs 2.278
  BPC): this task/budget is optimization/data-limited, not simply parameter
  limited. It is still ~19 points above ARC N256.
- The non-neural matched-192k context4 majority lookup is even stronger on
  token accuracy (0.5032) than all matched TFs (max 0.4712), showing strong
  exact-context repetition in this small corpus; Transformer BPC (2.28-2.52)
  is far below unigram (3.57), capturing uncertainty rather than only argmax
  hit rate.
- ARC's raw NLL slightly beats unigram BPC (3.37-3.43 vs3.57) but token accuracy
  only slightly exceeds/tracks unigram (0.244-0.263 vs0.257); it fails to exploit
  context4 at this budget. Width 64->256 does not improve token accuracy.

### Learning rules and extra training

- EMA(0.99) from the same ARC trajectory improves mean test BPC at all 3 widths
  with **3/3 paired BPC wins** (N64 3.3853->3.3836; N128 3.3735->3.3695; N256
  3.4336->3.4242), but token-accuracy wins are only 0/3, 2/3, 1/3. Effect is
  tiny and does not close the language gap.
- Longer ARC training (`arc_lang_20k_v1`, 20000 updates, 3.33x updates):
  N64 token 0.2675 / BPC 3.3134; N128 token 0.2669 / BPC 3.2929 (EMA BPC
  3.2878). It improves over 6000 updates but remains >14 points below even the
  matched-TF 6000-step baselines.

## CPU inference speed (`speed_bench.py`, `speed_bench.json`)

CPU single thread, FP32, batch 512 deterministic test windows, median of 50
reps after 5 warmups; e2e includes ARC encode+rollout+nearest-code decode or
Transformer forward+argmax. Same hardware/BLAS/thread count for both. (ARC has
no GPU implementation in this study; GPU Transformer latency is not compared.)

| pair | ARC ms/batch (ms/window) | Transformer ms/batch (ms/window) | speed ratio |
|---|---:|---:|---:|
| ARC N64 vs TF_match_N64 | 9.975 (0.0195) | 9.658 (0.0189) | TF 1.03x faster |
| ARC N128 vs TF_match_N128 | 20.388 (0.0398) | 17.099 (0.0334) | TF 1.19x faster |
| ARC N256 vs TF_match_N256 | 33.743 (0.0659) | 39.275 (0.0767) | ARC 1.16x faster |
| ARC N256 vs TF_strong_d64L4 | 33.743 (0.0659) | 53.343 (0.1042) | ARC 1.58x faster |

At matched budgets latency is comparable/mixed (TF faster at N64/N128, ARC
faster at N256); the larger strong TF is slower than ARC N256 but also only
similar-quality to N256 while using ~3x MAC. **There is no >=3x speed advantage
for ARC over a stronger Transformer at equal quality here; and ARC is far
behind on quality.** The docs' long-term targets (equal quality, <=0.1x
params/MAC, >=3x speed) are not met.

## Verification

`verify_language.py`: **34/34 PASS** (frozen core, data metadata/baselines,
6000/20000-update ARC matrices/summaries/curves, Transformer matrices/summaries/
curves, budget matching, dominance/unigram/lookup/longer-training/EMA checks,
speed JSON structure and ratio checks).

## Limits

- 16-symbol quasi-language (top15+unk) on TinyShakespeare, not TinyStories;
  no literal TinyStories dataset/checkpoint was available locally for this run.
- Fixed external 4-bit code interface and Gaussian NLL objective for ARC vs
  learned embeddings/softmax CE for Transformer; external codebook cost is
  counted in encode/decode latency but not W parameters.
- Only 192,000 training windows per 6000-update run (~19% of train split), 3
  seeds, context4; both ARC and matched TFs are optimization/data-limited;
  longer/more data and interface changes remain future work.
- Training hardware differs (ARC CPU FP64 vs Transformer GPU), so speed
  comparison is CPU-inference only. No frontier/language or speed-superiority
  claim is supported by this pilot.
