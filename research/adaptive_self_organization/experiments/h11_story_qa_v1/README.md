# H11/R14/R15 synthetic story-QA latest-location reasoning with tuned KV-cache Transformer v1

Status: **COMPLETE — `H11_STORY_QA_KV_COMPARISON_NOT_SUPPORTED`; all six models `NOT_LEARNED` under frozen 3/3 validation gate; independent verifier PASS 6/6.** New learning attempts **18**; ledger **1,871/2,000** (remaining 129).

Fresh data seed 2026126300, model seeds 2026126301–6303. bAbI-like synthetic story-QA toy: stories contain k facts `[PERSON,WENT,PLACE,SEP]` over 4 persons (tokens0–3) and 4 places (tokens4–7), so repeated visits overwrite earlier locations; question `[ASK,PERSON_q,WHERE,END]` asks person q's latest place, with q chosen among persons appearing in the story. Target is 4-way place class; story length 4k+4. Train k=4 (L20, 2048 rows), validation k=4 (L20, 512), test k=4/6/8 (L20/28/36, 1024 each). Train label counts [511,485,494,558]; test k4 [252,258,266,248], k6 [250,264,232,278], k8 [270,223,264,267] (near-balanced). 5000 updates, batch64, clip1.0, CPU single thread, 6 models × 3 seeds = 18 runs all `ok`.

- `ARC_W14` / `ARC_W28` / `ARC_W56`: `StoryRNN`, fixed dense W, learned token embedding 13×width, fixed 4-class pair-difference readout `(h0−h1,h2−h3,h4−h5,h6−h7)/sqrt2`, params 378/1148/3864, fixed state bytes 56/112/224.
- `TFKV_D16_LR0003` / `LR0010` / `LR0030`: `StoryTransformerClassifier` (2-layer causal relative-bias d16/nhead2/ff32, max_rel8, 4-class head, params4772, real incremental KV cache), Adam lr {0.0003,0.001,0.003}. Validation-only selection: highest validation pass count (n/3), lower median validation one-hot MSE, then fixed LR order.

## Results (medians over 3 seeds; test accuracy per k, pass count/3 validation)

| Model | Val pass | Median val acc | Params | Test acc k4/L20 | k6/L28 | k8/L36 | Verdict | CPU s |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| ARC_W14 | 0/3 | 0.607 | 378 | 0.585 | 0.531 | 0.530 | NOT_LEARNED | 36.98 |
| ARC_W28 | 0/3 | 0.664 | 1,148 | 0.671 | 0.604 | 0.579 | NOT_LEARNED | 39.64 |
| ARC_W56 | 0/3 | 0.754 | 3,864 | 0.737 | 0.655 | 0.641 | NOT_LEARNED | 45.50 |
| TFKV_D16_LR0003 | 0/3 | 0.572 | 4,772 | 0.545 | 0.490 | 0.489 | NOT_LEARNED | 37.42 |
| TFKV_D16_LR0010 | 0/3 | 0.537 | 4,772 | 0.540 | 0.470 | 0.467 | NOT_LEARNED | 37.55 |
| TFKV_D16_LR0030 (validation-selected) | **1/3** | 0.512 | 4,772 | 0.504 | 0.452 | 0.456 | NOT_LEARNED | 37.92 |

- Gate: final validation accuracy ≥0.90 on all 3 seeds. None of the six models satisfied it, so all model verdicts are `NOT_LEARNED` under frozen rules; overall `H11_STORY_QA_KV_COMPARISON_NOT_SUPPORTED` because selected TF and no ARC model were SUPPORTED.
- **Seed instability nuance:** validation-selected TFKV_D16_LR0030 was selected because seed 2026126301 reached val acc 1.000 (test k4 1.000, k6 0.972, k8 0.886), while its other two seeds stayed near chance (~0.50 test); median test accuracy therefore ~0.50. This is a single-seed learning success, not 3/3 reproducible learning and not a supported claim. ARC_W56 had the highest ARC median validation accuracy 0.754 but 0/3 validation passes; its test accuracy declined with length from 0.737 (L20) to 0.641 (L36). Most models were only partly above 4-class chance 0.25 (median ~0.50–0.75), never reaching gate.
- The task exposed training instability / difficulty for both fixed-state ARC and the minimal Transformer under MSE-to-one-hot training; no result supports H11 reasoning capability or the selected-Transformer comparison.
- **Measured memory (batch1):** ARC fixed state 56/112/224 bytes constant with length; Transformer KV cache 5,120 (L20) / 7,168 (L28) / 9,216 (L36) bytes, 1.8× linear across test lengths; cached-vs-full logits max diff ≤1.79e-7. Implementation-specific tensor bytes only, not efficiency proof.

## Verification and limits

Independent verifier `h11st_verify.py`: **PASS 6/6**. Pre-run manifest 10 text files + dataset raw SHA256 `a027e482611c37af16ef15346953c8f5b1cd8832ac5e17aa16ee27a8c5b8dbe9`; archive 37 files / 451,077 bytes full-hash checked (data1, records18, checkpoints18); 18-run grid/records all `ok`; checkpoint replay max diff 5.662e-7 (≤1e-5; accuracy/MSE ≤1e-6), params/state/cache bytes checked; summary, validation-only selection, verdicts, memory comparison and ledger (18 new, cumulative 1,871/2,000) recomputed. Limits: synthetic13-token story-QA latest-location toy, 4 persons/places, train L20/test L20/28/36, ARC widths14/28/56 vs one minimal2-layer relative-bias Transformer size with 3 LRs, 3 fresh seeds, CPU only, MSE-to-one-hot training; no natural language, open-domain semantics/reasoning, scaled Transformer, wall-clock efficiency or broad H11/R14/R15/final-target claim.
