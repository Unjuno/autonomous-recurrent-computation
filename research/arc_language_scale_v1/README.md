# Scaled pure Original ARC quasi-language (context 8, 4 widths, 10k updates) vs matched & strong GPT Transformer

Scaled follow-up to `research/arc_quasi_language_v1`. Fixed architecture
(`arc/core.py` unchanged, text SHA256
`888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597`), now trained
through a verified GPU PyTorch implementation of the identical dynamics.

## Backend equivalence (`arc_core_torch.py`, `verify_core_equivalence.py`)

Pure ARC forward/BPTT implemented with PyTorch for GPU use; no added parameters
or modules. On random float64 data (B8, N16, steps8, prep4 output times 4..7):
forward max abs diff `3.89e-16`, MSE loss/grad diff `<=1.11e-16`, Gaussian
codebook NLL loss/grad diff `1.33e-15`. `core_equivalence.json` PASS.

## Data and protocol (`language_data_ctx8.py`)

- Same TinyShakespeare 16-symbol vocabulary (top15 train chars + `<unk>`) and
  90/5/5 split as the prior pilot; **context increased 4 -> 8**; next symbol.
- Fixed external 4-bit code per token: input 8*4=32 bipolar bits in state
  coords 0..31 (rest zero); 4 output bits read at columns `prep..prep+3`
  (horizon `prep+4`), nearest-code decode. No learned embedding/head/injection.
- Evaluation: deterministic 8192-window subsets of val/test; train 1,003,848
  windows. Baselines: unigram test token acc 0.2534, smoothed BPC 3.586;
  context8-majority full train 0.4547 token acc; context8-majority trained on
  320k sampled windows (=10000*32 updates, same data exposure as models)
  **0.3820 token acc** (161,812 contexts seen).
- Training budget: **10,000 updates × batch32 = 320,000 windows** (1.67x the
  prior 6000-update/192k-window pilot), AdamW wd0.01 + cosine, clip1, FP32 GPU.
  Seeds 0-2; widths 64/128/256/512 (up to 2x prior max width).
- Split effect (`ctx8_prep4` vs `ctx8_prep0`): outputs at times 4..7 (4 prep
  updates, horizon8, 8*N² MAC/pred) vs times0..3 (no prep, horizon4, 4*N²).
- EMA(0.99) evaluated from each same trajectory; optional context-truncation
  curriculum (`ctx8_curric`: first 4000 updates zero first half/oldest 4
  tokens, then full context).

## Width-dependent learning rate is necessary

Seed0 LR probe over 10,000 updates/prep4 (`lr_probe_summary.json`, raw probe
files retained):

| width | 3e-3 | 1.5e-3 | 1e-3 | 5e-4 | selected |
|---:|---:|---:|---:|---:|---|
| 64 | **0.3668** | 0.3588 | 0.3450 | 0.3136 | 3e-3 -> 3e-4 |
| 128 | **0.3925** | 0.3870 | **0.3927** | 0.3654 | 1e-3 -> 1e-4 (3-seed stability) |
| 256 | 0.0459 (collapse) | 0.4037 | **0.4058** | 0.3972 | 1e-3 -> 1e-4 |
| 512 | 0.2264 | 0.0530 (collapse) | 0.2660 | **0.4081** | 5e-4 -> 5e-5 |

Naive fixed lr3e-3 at width256/512 collapses (preserved in
`arc_ctx8_prep4_untuned_lr3e3_*`: means 0.1197/0.1112 token acc, BPC
3.844/3.983). With width-dependent lr, ARC scales stably to width512.

## Pure Original ARC results (`arc_ctx8_prep4_*`, `arc_ctx8_prep0_*`, `arc_ctx8_curric_*`)

3-seed means; raw final and EMA(0.99) from same trajectory.

| arm | width | params | MAC/pred | raw test token acc | raw test BPC | EMA token | EMA BPC | EMA wins tok/BPC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| prep4 (h8) | 64 | 4,096 | 32,768 | 0.3677 | 3.2336 | 0.3688 | 3.2319 | 1/3 |
| prep4 (h8) | 128 | 16,384 | 131,072 | 0.3889 | 3.1575 | 0.3896 | 3.1570 | 2/2 |
| prep4 (h8) | 256 | 65,536 | 524,288 | 0.4044 | 3.0881 | 0.4048 | 3.0871 | 1/3 |
| prep4 (h8) | 512 | 262,144 | 2,097,152 | **0.4083** | **3.0727** | **0.4095** | **3.0693** | 3/3 |
| prep0 (h4) | 64 | 4,096 | 16,384 | 0.2614 | 3.3969 | 0.2592 | 3.3943 | 1/3 |
| prep0 (h4) | 128 | 16,384 | 65,536 | 0.2605 | 3.3888 | 0.2620 | 3.3870 | 3/3 |
| prep0 (h4) | 256 | 65,536 | 262,144 | 0.2657 | 3.3464 | 0.2666 | 3.3443 | 3/2 |
| prep0 (h4) | 512 | 262,144 | 1,048,576 | 0.2438 | 3.4023 | 0.2456 | 3.4000 | 3/3 |
| curric 4k | 64 | 4,096 | 32,768 | 0.3616 | 3.2708 | 0.3633 | 3.2688 | 2/2 |
| curric 4k | 128 | 16,384 | 131,072 | 0.3811 | 3.1763 | 0.3833 | 3.1756 | 3/1 |
| curric 4k | 256 | 65,536 | 524,288 | 0.4013 | 3.0968 | 0.4023 | 3.0958 | 1/2 |
| curric 4k | 512 | 262,144 | 2,097,152 | 0.4066 | 3.0809 | 0.4082 | 3.0783 | 2/3 |

Findings:

- **Context8 scaling helps ARC substantially vs prior context4**: N64 token
  accuracy rises from 0.263 (prior 6k updates, context4) to 0.368 (this study,
  10k updates, context8 + prep4), and width512 reaches 0.408 / BPC3.073. This is
  a substantial improvement; N128/N256/N512 exceed the matched-192k-context8
  majority baseline (0.3820), while N64 remains below it; all are far below
  Transformer.
- **Prep/horizon is a large lever**: prep4 (horizon8) beats prep0 (horizon4) by
  +10.6 to +16.5 token points and -0.16 to -0.33 BPC at all widths, at 2x
  inference MAC. Without prep, width scaling does not improve quality.
- **Width scaling with tuned lr** is monotonic in raw token accuracy and BPC:
  0.3677 (N64) -> 0.3889 (N128) -> 0.4044 (N256) -> 0.4083 (N512), but
  saturates strongly from N256 to N512 (+0.39 point for +2x params/MAC).
- **EMA(0.99)** gives a small but consistent mean BPC improvement at all main
  widths (paired BPC wins 3/2/3/3) but token accuracy wins only 1/2/1/3; it is
  not the main lever.
- **Context-truncation curriculum is slightly negative** at all widths
  (0.3616/0.3811/0.4013/0.4066 vs prep4), preserved as a negative result.
- Previous context4 strong/compact TFs outperformed ARC; here we construct
  fresh matched-budget context8 TFs at widths 64/128/256/512 and a 3.05x-budget
  strong d128L4 reference (see below).

## Matched and strong Transformer comparison (`baseline_tf_ctx8.py`)

Causal GPT-style decoder (token+position embedding, pre-LN causal self-attn,
GELU MLP, final LN, untied head), same context8 data, batch-index streams,
10,000 updates/batch32, AdamW wd0.01 + cosine, cross-entropy. Configs chosen
so params and MAC/pred closely match ARC at horizon8; per-model LR tuned by a
seed0 3000-update validation probe (`tf_lr_probe_summary.json`):
N64/N128/N256 lr3e-3->3e-4; N512 lr1e-3->1e-4; strong d128L4 lr5e-4->5e-5.
CUDA-graph training on the same GPU.

| model | d/heads/layers/ff | params (ratio vs ARC) | MAC/pred (ratio) | test token acc mean+/-sd | test BPC mean+/-sd |
|---|---|---:|---:|---:|---:|
| ARC N64 prep4 | width64 | 4,096 | 32,768 | 0.3677 +/- 0.0068 | 3.2336 +/- 0.0097 |
| ARC N128 prep4 | width128 | 16,384 | 131,072 | 0.3889 +/- 0.0038 | 3.1575 +/- 0.0036 |
| ARC N256 prep4 | width256 | 65,536 | 524,288 | 0.4044 +/- 0.0018 | 3.0881 +/- 0.0077 |
| ARC N512 prep4 | width512 | 262,144 | 2,097,152 | 0.4083 +/- 0.0019 | 3.0727 +/- 0.0108 |
| **TF_match_N64** | 10/2/4/20 | 4,076 (0.995x) | 32,000 (0.977x) | **0.4364 +/- 0.0037** | **2.4754 +/- 0.0039** |
| **TF_match_N128** | 16/4/7/32 | 16,256 (0.992x) | 131,072 (1.000x) | **0.4686 +/- 0.0022** | **2.3067 +/- 0.0062** |
| **TF_match_N256** | 44/4/4/88 | 65,752 (1.003x) | 523,776 (0.999x) | **0.4778 +/- 0.0011** | **2.2456 +/- 0.0120** |
| **TF_match_N512** | 80/4/4/240 | 263,216 (1.004x) | 2,099,200 (1.001x) | **0.4847 +/- 0.0039** | **2.2199 +/- 0.0021** |
| TF_strong_d128L4 | 128/4/4/512 | 798,480 (3.046x ARC512) | 6,373,376 (3.039x) | 0.4832 +/- 0.0010 | 2.2259 +/- 0.0056 |

Findings:

- **Matched GPT Transformers still clearly beat pure ARC at every scaled
  budget**: +6.9 / +8.0 / +7.3 / +7.6 token-accuracy points and -0.76 / -0.85 /
  -0.84 / -0.85 BPC at N64/128/256/512, with params within 1% and MAC within
  3%. All matched TFs exceed the matched-context8-majority baseline (0.3820);
  ARC only exceeds it at N128/N256/N512.
- The gap narrowed compared with the prior context4 study (ARC token 0.244-0.263
  vs TF 0.429-0.471, gap ~16.6-22.7 points; here gap ~6.9-8.0 points), so
  context/horizon/scaled training helps ARC substantially, but the qualitative
  loss remains.
- The 3.05x-budget strong d128L4 reference does **not** beat matched TF_N512 at
  the same 10k updates (0.4832 vs 0.4847 token; 2.2259 vs 2.2199 BPC): this
  data/update scale is optimization/data-limited rather than parameter-limited.
  It still beats ARC N512 by +7.5 points/-0.85 BPC while spending ~3x params/MAC.
- EMA(0.99) helps ARC BPC marginally (3/2/3/3 paired wins at N64/128/256/512)
  but does not change the conclusion. Context-truncation curriculum is slightly
  worse at every width (negative preserved).

## Inference speed on the same GPU (`speed_bench_ctx8.py`, `speed_bench_ctx8.json`)

CUDA GPU FP32, same RTX3080 Laptop GPU for both; deterministic test windows;
median of 50 synchronized reps after 5 warmups; end-to-end includes ARC
bit-encode + 8-step rollout + nearest-code decode, or Transformer forward +
argmax. Batch512 (throughput) and batch1 (latency).

| batch | pair | ARC ms | TF ms | TF speedup |
|---:|---|---:|---:|---:|
| 512 | N64 vs TF_match_N64 | 12.611 | 7.195 | **1.75x** |
| 512 | N128 vs TF_match_N128 | 12.504 | 10.752 | **1.16x** |
| 512 | N256 vs TF_match_N256 | 11.462 | 6.604 | **1.74x** |
| 512 | N512 vs TF_match_N512 | 13.375 | 6.480 | **2.06x** |
| 512 | N512 vs TF_strong_d128L4 | 13.375 | 6.174 | **2.17x** |
| 1 | N64 vs TF_match_N64 | 18.235 | 6.206 | **2.94x** |
| 1 | N128 vs TF_match_N128 | 15.686 | 11.126 | **1.41x** |
| 1 | N256 vs TF_match_N256 | 15.924 | 6.284 | **2.53x** |
| 1 | N512 vs TF_match_N512 | 15.494 | 5.445 | **2.85x** |
| 1 | N512 vs TF_strong_d128L4 | 15.494 | 5.661 | **2.74x** |

**The Transformer is faster than ARC in every pair** (1.16x-2.94x), on both
batch512 and batch1, including the 3.05x-budget strong reference. ARC has no
speed advantage here, let alone the docs' >=3x equal-quality target; combined
with worse quality, all frontier efficiency/speed targets remain unmet.

## Verification

`verify_language_scale.py` checks torch-core equivalence, data baselines,
all 36 ARC runs across three arms, 15 Transformer runs, accounting/budget
matching, LR probe selections, negative fixed-lr collapse/curriculum, EMA,
result dominance, and GPU speed JSON/ratios. **41/41 PASS** (also preserved
untuned fixed-lr collapse files).

## Limits

16-symbol TinyShakespeare quasi-language (top15+unk), not literal TinyStories
or a frontier corpus; fixed 4-bit ARC interface; 3 seeds; 10,000 updates
(320k windows, ~32% of one train pass); training hardware unified on GPU FP32
for both model families; speed only GPU FP32 batch512/batch1 on one laptop
RTX3080; no frontier/equal-quality speed claim.
