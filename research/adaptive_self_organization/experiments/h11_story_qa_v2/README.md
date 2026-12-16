# H11/R14/R15 synthetic story-QA latest-location reasoning with cross-entropy objective v2

Status: **COMPLETE — `H11_STORY_QA_CE_KV_COMPARISON_NOT_SUPPORTED`; all six models `NOT_LEARNED` under frozen 3/3 validation gate; independent verifier PASS 6/6.** New learning attempts **18**; ledger **1,889/2,000** (remaining 111).

Fresh data seed 2026126400, model seeds 2026126401–6403. Same synthetic bAbI-like story-QA task as separately frozen v1 (4 persons, 4 places, k facts `[PERSON,WENT,PLACE,SEP]` with latest visit overwriting, question `[ASK,PERSON_q,WHERE,END]` asking latest place of a person appearing in the story; 4-way place class), with fresh dataset and model seeds and **training loss changed from one-hot MSE to cross-entropy**. Train k=4 (L20, 2048 rows, label counts [516,496,490,546]), validation k=4 (L20, 512, [120,124,141,127]), test k=4/6/8 (L20/28/36, 1024 each; counts k4 [245,254,277,248], k6 [254,252,248,270], k8 [248,265,245,266]). 5000 updates, batch64, clip1.0, CPU single thread; 6 models × 3 seeds = 18 runs all `ok`.

- `ARC_W14` / `ARC_W28` / `ARC_W56`: `StoryRNN` fixed-state dense W, learned token embedding 13×width, fixed 4-class pair-difference readout `(h0−h1,h2−h3,h4−h5,h6−h7)/sqrt2`, params 378/1148/3864, fixed state bytes 56/112/224, lr0.003.
- `TFKV_D16_LR0003` / `LR0010` / `LR0030`: `StoryTransformerClassifier` (2-layer causal relative-bias d16/nhead2/ff32, max_rel8, 4-class head, params4772, real incremental KV cache), Adam lr {0.0003,0.001,0.003}; validation-only selection: highest val pass count (n/3), lower median validation cross-entropy, fixed LR order.

## Results (medians over 3 seeds; test accuracy per k, validation pass count/3)

| Model | Val pass | Median val acc | Median val CE | Params | Test acc k4/L20 | k6/L28 | k8/L36 | Verdict | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| ARC_W14 | 0/3 | 0.545 | 1.040 | 378 | 0.534 | 0.441 | 0.456 | NOT_LEARNED | 36.88 |
| ARC_W28 | 0/3 | 0.527 | 1.099 | 1,148 | 0.540 | 0.465 | 0.470 | NOT_LEARNED | 39.50 |
| ARC_W56 | 0/3 | 0.564 | 1.099 | 3,864 | 0.538 | 0.470 | 0.484 | NOT_LEARNED | 45.55 |
| TFKV_D16_LR0003 | 0/3 | 0.539 | 0.924 | 4,772 | 0.530 | 0.456 | 0.457 | NOT_LEARNED | 37.67 |
| TFKV_D16_LR0010 | 0/3 | 0.539 | 1.011 | 4,772 | 0.508 | 0.446 | 0.438 | NOT_LEARNED | 37.42 |
| TFKV_D16_LR0030 (validation-selected) | **2/3** | **1.000** | **0.00206** | 4,772 | **0.999** | **0.963** | **0.837** | NOT_LEARNED | 37.52 |

- Frozen gate requires final validation accuracy ≥0.90 on all 3 seeds. None of the six models met it; all six are `NOT_LEARNED` under frozen rules, so overall `H11_STORY_QA_CE_KV_COMPARISON_NOT_SUPPORTED`.
- **Validation-selected TFKV_D16_LR0030 nuance:** two of three fresh seeds learned stably and generalized: seed 2026126401 val 1.000 / CE 0.002, test k4 0.999 / k6 0.963 / k8 0.837; seed 2026126403 val 1.000 / CE 0.000, test k4 1.000 / k6 0.990 / k8 0.900. Seed 2026126402 failed (val 0.455 / CE 1.500; test k4 0.504 / k6 0.397 / k8 0.396). Because the frozen criterion demands 3/3 seeds, model verdict is NOT_LEARNED and no aggregate support is claimed; the 2/3 success is a clear descriptive improvement over the single-seed success in separately preregistered v1, but still seed-unstable.
- ARC under cross-entropy training stayed near chance (4-class chance 0.25; test medians 0.44–0.54) at all widths14/28/56, with 0/3 validation passes. Cross-entropy did not stabilize ARC on this toy task. No ARC width was SUPPORTED, so overall cannot be supported even though two selected-TF seeds reached strong test accuracy.
- **Measured memory (batch1):** selected Transformer KV cache 5,120 / 7,168 / 9,216 bytes at L20/28/36 (1.8× linear); ARC fixed state 56 / 112 / 224 bytes constant. Cached-vs-full logits max abs diff 7.629e-6 (≤1e-5). Implementation-specific tensor bytes only, not efficiency proof.

## Verification and limits

Independent verifier `h11sq2_verify.py`: **PASS 6/6**. Pre-run manifest 10 text files + dataset raw SHA256 `9fefa2ce771f91274ed0e24c55d947a68a0fd611fb0bc8d617abe7c720263569`; archive 37 files / 451,367 bytes full-hash checked (data1, records18, checkpoints18); 18-run grid/records all `ok`; checkpoint replay max diff 7.629e-6 ≤1e-5 with accuracy/CE/params/state/KV cache checks; summary, validation-only selection, verdicts, memory comparison and ledger (18 new, cumulative 1,889/2,000) recomputed. Limits: synthetic13-token latest-location story-QA toy, 4 persons/places, train L20/test L20/28/36, ARC widths14/28/56 vs one minimal2-layer relative-bias Transformer size with 3 LRs, cross-entropy objective, 3 fresh seeds, CPU only; no natural language, open-domain semantics/reasoning, scaled Transformer, wall-clock efficiency or broad H11/R14/R15/final-target claim.
