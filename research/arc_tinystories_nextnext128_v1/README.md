# Fresh nextnext128MiB TinyStories chunk, 24MiB train: ARC1024 vs matched/strong GPT

Study `arc_tinystories_nextnext128_v1` (2026-12-31). Uses fresh global bytes
256-384MiB of real TinyStoriesV2-GPT4-train, disjoint from all earlier 0-256MiB
data. Local gitignored raw chunk
`research/arc_lm/data/tinystories_v2_train_nextnext128m.txt`: **134,217,728 bytes**,
SHA256 `0e73be722872036f7a80e7111a9a534e838c281190a9705e12869b17883ef2d6`.
**Original ARC core unchanged** (frozen hash checked).

## Data split and baselines (`tinystories_data_nextnext128.py`)

- Official vocab16 (top15 train bytes + `<unk>`), context8, fixed 4-bit input
  (32 coords) / fixed simplex15 15-bit output codebook, prep4, horizon19.
- **train**: offset0, `25,165,832` chars -> **25,165,824 windows** =
  batch4096 × **6,144 updates** full epoch (24MiB+8 chars; 12288×2048,
  3072×8192). **val** offset67,108,864 32MiB -> 33,554,424 windows (eval8192);
  **test** offset100,663,296 32MiB -> 33,554,424 windows (eval8192). Disjoint.
- Baselines test_eval8192: unigram token **0.186890** / smoothed BPC **3.617557**;
  context8-majority token **0.720337** (1,066,942 contexts seen, 98.05% seen,
  seen-only acc0.730951).

## Protocol (seed0 each; full epoch)

- ARC: pure Original ARC via verified fast exact backend, width1024, lr6e-4->6e-5,
  wd0.01, sigma_scale0.5, batch4096, 6144 updates, simplex15, prep4, horizon19,
  params1,048,576, MAC19,922,944.
- TF baselines same windows/permutations/batch/updates, bf16 train/FP32 eval:
  - `TF_match_H19_w1024`: d208 h8 L2 ff824, params1,048,112, MAC19,965,504,
    lr3e-3->3e-4.
  - `TF_strong_H19_w1024`: d256 h2 L2 ff1004, params1,572,584, MAC29,942,784,
    lr2e-3->2e-4 (validation-selected lr2 from the prior fresh next128 slice;
    no new test tuning).

## Full-epoch results (seed0; fresh24MiB train)

| model | test token | test BPC | val token / BPC | wall s |
|---|---:|---:|---:|---:|
| ARC1024 raw | 0.704834 | 1.273825 | 0.708862 / 1.281696 | 869.2 |
| ARC1024 EMA.99 | 0.704834 | 1.263829 | — | — |
| **ARC1024 EMA.995** | **0.705322** | 1.262543 | — | — |
| **TF_match_H19_w1024** | 0.702393 | **1.229439** | 0.712891 / 1.229063 | 440.2 |
| TF_strong_H19_w1024 lr2 | 0.702759 | 1.248057 | 0.708130 / 1.250839 | 488.8 |

- **Metric split on this fresh24MiB slice**: ARC1024 EMA.995 token accuracy
  `0.705322` beats both matched TF (`0.702393`, +0.29pt) and strong TF
  (`0.702759`, +0.26pt), but ARC BPC `1.262543` loses clearly to matched
  `1.229439` (+0.0331 worse) and strong `1.248057` (+0.0145 worse).
- Matched vs strong TF splits too: strong token slightly higher (+0.037pt),
  matched BPC lower (-0.0186). Context8-majority token **0.720337** remains far
  above all neural models.
- Cross-slice unpaired comparison vs prior fresh next128 20MiB slice
  (ARC EMA.995 `0.713623/1.266783`): new 24MiB ARC token is worse (-0.83pt) but
  BPC slightly better (-0.00424); different fresh chunk/data, mixed trend only.
- No overall superiority: BPC still loses to both GPT baselines and token still
  loses to context8 majority.

## GPU speed (`speed_bench_nextnext128.py`, seed0 fresh weights, RTX3080 FP32)

| pair | batch1 ARC/TF ms | TF speedup | batch512 ARC/TF ms | TF speedup |
|---|---:|---:|---:|---:|
| ARC1024 vs matched TF1024 | 7.675 / 0.932 | **8.23x** | 12.880 / 10.675 | **1.21x** |
| ARC1024 vs strong TF1024 | 7.675 / 0.894 | **8.58x** | 12.880 / 10.141 | **1.27x** |

No ARC GPU-speed advantage on fresh24MiB models.

## Verification and limits

`verify_tinystories_nextnext128.py`: **10/10 PASS** (core hash, fast backend
equiv, chunk hash/splits/baselines, ARC/TF protocol/accounting/summary/curves,
split result and cross-slice checks, speed JSON/ratios). `verify_fast_backend.py`
PASS; relevant prior verifiers/all-work pass.

Limits: seed0 only, fresh24MiB train slice (not full128MiB chunk or2GB corpus),
strong lr reused from prior validation selection, speed seed0 only, fixed
16-symbol interface, no frontier-scale LM; frontier/equal-quality targets
remain unmet.
