# Fresh next128MiB TinyStories chunk, 20MiB train slice: ARC1024 vs matched/strong GPT

Study `arc_tinystories_next128_v1` (2026-12-31). Uses newly acquired next 128MiB
of real TinyStoriesV2-GPT4-train (global bytes134,217,728..268,435,455),
completely disjoint from all earlier 0..128MiB data. Local gitignored file
`research/arc_lm/data/tinystories_v2_train_next128m.txt`: **134,217,728 bytes**,
SHA256 `3cf5e2afa2738c0ff474b24533a6e2fb8022879ab727d41dd3beba6209897ead`.
**Original ARC core unchanged** (frozen hash checked); only training/data/backend.

## Data/split (`tinystories_data_next128.py`, `data_baselines.json`)

- Chunk global offset `134,217,728`; token stream top15 train bytes + `<unk>`
  computed on the new train slice only; vocab16, context8, 4-bit fixed input bits
  (32 coords) and fixed output codebook (`simplex15`, 15 bits, horizon19 including
  prep4).
- **train** offset0, `20,971,528` chars -> **20,971,520 windows** =
  batch4096 × **5,120 updates** full epoch (also 10240×2048, 2560×8192).
  val offset33,554,432, 32MiB -> 33,554,424 windows (eval8192);
  test offset67,108,864, 32MiB -> 33,554,424 windows (eval8192). All disjoint.
- Baselines on fresh test_eval8192:
  - unigram test token acc **0.189819**, smoothed BPC **3.602914**;
  - context8-majority test token acc **0.725830** (990,672 contexts seen,
    97.81% seen fraction, seen-only acc0.738550).
- This is the next-data-scale step after `arc_tinystories_prefix128_v1`
  (fresh16MiB slice on bytes64-128MiB).

## Protocol and validation-only strong LR selection

- ARC pure Original ARC via verified exact fast torch backend
  (`fast_backend_equivalence.json` copied from prefix128 study): width1024,
  seed0, lr6e-4->6e-5, wd0.01, sigma_scale0.5, batch4096, 5120 updates,
  codebook simplex15 (15 bits), prep4, horizon19, params1,048,576,
  MAC/prediction19,922,944.
- TF baselines: same data/windows/permutations/batch/updates, bf16 training,
  FP32 eval, AdamW cosine.
  - `TF_match_H19_w1024`: d208, heads8, layers2, ff824, L19 (11 pad),
    params1,048,112, MAC19,965,504, lr3e-3->3e-4.
  - `TF_strong_H19_w1024`: d256, heads2, layers2, ff1004, L19,
    params1,572,584, MAC29,942,784; LR selected on validation from 300-update
    sweeps: lr1.5e-3 val0.581665/1.846920; **lr2e-3 val0.587280/1.824660**
    (selected: highest val token + lowest val BPC); lr2.5e-3
    val0.583862/1.855386. Full run used lr2e-3->2e-4.

## Full-epoch results (paired seeds0,1; fresh 20MiB train)

| model / seed | test token | test BPC | val token / BPC |
|---|---:|---:|---:|
| ARC1024 raw s0 | 0.708008 | 1.282000 | 0.696655 / 1.301602 |
| ARC1024 raw s1 | 0.712769 | 1.280318 | 0.694092 / 1.295679 |
| ARC1024 EMA.99 s0 / s1 | 0.712402 / 0.715698 | 1.268079 / 1.268640 | — |
| **ARC1024 EMA.995 s0 / s1** | **0.712646 / 0.714600** | **1.266429 / 1.267137** | — |
| **ARC1024 EMA.995 mean±sd (n=2)** | **0.713623 ± 0.001381** | **1.266783 ± 0.000500** | — |
| **TF_match_H19_w1024 s0 / s1** | **0.716675 / 0.716064** | **1.225941 / 1.226412** | 0.702515 / 1.257701 (s0); 0.702026 / 1.240795 (s1) |
| **TF_match_H19_w1024 mean (n=2)** | **0.716370 ± 0.000432** | **1.226177 ± 0.000333** | 0.702271 ± 0.000345 / 1.249248 ± 0.011954 |
| TF_strong_H19_w1024 lr2 s0 / s1 | 0.712769 / 0.709351 | 1.251943 / 1.259641 | 0.696411/1.273900; 0.700928/1.267507 |
| TF_strong_H19_w1024 lr2 mean (n=2) | 0.711060 ± 0.002417 | 1.255792 ± 0.005443 | 0.698669 ± 0.003194 / 1.270703 ± 0.004520 |

- Matched TF1024 beats ARC1024 EMA.995 on **both** token accuracy and BPC on
  **both seeds (2/2 each)**; mean margins +0.275pt token / -0.0406 BPC
  (seed0 +0.40pt/-0.0405; seed1 +0.15pt/-0.0407). It also beats ARC raw by more.
- Strong TF1024 lr2 vs ARC EMA.995 is a **metric split across seeds**: strong
  wins BPC on 2/2 seeds (mean -0.0110) but token accuracy only 1/2 (mean ARC
  +0.256pt; s0 strong +0.012pt, s1 ARC +0.525pt). Matched TF beats strong TF
  on both metrics on 2/2 seeds (mean +0.531pt / -0.0296 BPC), so the
  strong-vs-matched optimization gap persists on fresh data.
- Context8-majority token accuracy `0.725830` remains above every neural model
  mean here (ARC EMA.995 mean `0.713623`, matched TF `0.716370`, strong TF
  `0.711060`).
- Cross-slice unpaired trend: ARC1024 EMA.995 improves from the earlier fresh16MiB
  slice `0.702209/1.292193` to fresh20MiB seed0 `0.712646/1.266429`
  (+1.04pt / -0.0258 BPC), but matched TF on the new slice is still ahead;
  data scaling has not closed the gap. This is a cross-slice trend only
  (different chunk/data, not paired).

## GPU speed (fresh trained weights, RTX3080 Laptop FP32, median synchronized)

`speed_bench_next128.py` / `speed_bench_next128.json`: end-to-end encode+forward+
decode, batch1 and batch512, 5 warmups + 50 reps, same GPU both.

| pair | batch1 ARC ms / TF ms | TF speedup vs ARC | batch512 ARC ms / TF ms | TF speedup vs ARC |
|---|---:|---:|---:|---:|
| ARC1024 vs matched TF1024 | 8.372 / 1.074 | **7.80x** | 13.401 / 10.669 | **1.26x** |
| ARC1024 vs strong TF1024 | 8.372 / 1.070 | **7.83x** | 13.401 / 10.287 | **1.30x** |

No ARC GPU-speed advantage on fresh20MiB models.

## Verification and limits

`verify_tinystories_next128.py`: **16/16 PASS** (core hash, local fast backend
equivalence, chunk hash/splits/baselines, validation-only strong LR selection,
seed0/seed1 ARC+TF protocol/accounting/summary/curves, matched/strong dominance
assertions, 2-seed aggregate/wins, context8 majority, cross-slice trend, speed
JSON/ratio and TF speed assertions). `aggregate_multiseed.py` produces
`next128_multiseed_summary.json` from the two seeds' rows.
`verify_fast_backend.py` PASS; all relevant prior verifiers and all-work pass.

Limits: n=2 seeds (0,1), fresh20MiB train slice (not full 128MiB chunk or 2GB
corpus), 16-symbol fixed-code interface, speed measured on seed0 weights only,
no frontier-scale LM available, cross-slice trend is unpaired, and frontier/
equal-quality targets remain unmet.
