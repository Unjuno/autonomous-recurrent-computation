# H11/R14/R15 synthetic story-QA latest-location reasoning with tuned KV-cache Transformer v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H11_STORY_QA_V1.md`; experiment: `../experiments/h11_story_qa_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H11_STORY_QA_KV_COMPARISON_NOT_SUPPORTED`; all six models `NOT_LEARNED` under frozen gate; independent verifier PASS 6/6; new attempts 18; ledger 1,871/2,000 (remaining 129).

Fresh data seed 2026126300, model seeds 2026126301–6303. Synthetic bAbI-like story-QA: k facts `[PERSON,WENT,PLACE,SEP]` over 4 persons and 4 places (latest visit overwrites), then `[ASK,PERSON_q,WHERE,END]` asking person q's latest place; 4-way place classification. Train k=4 (L20, 2048), validation k=4 (L20, 512), test k=4/6/8 (L20/28/36, 1024 each). 5000 updates, batch64, clip1.0, CPU single thread; 6 models × 3 seeds=18 runs all `ok`.

- ARC fixed-state `StoryRNN` widths14/28/56, lr0.003, params378/1148/3864, fixed readout `(h0−h1,h2−h3,h4−h5,h6−h7)/sqrt2`, state bytes56/112/224.
- Transformer `StoryTransformerClassifier` 2-layer d16/nhead2/ff32 relative bias max_rel8, 4-class head, params4772, real KV cache, LR candidates {0.0003,0.001,0.003}; validation-only selection by highest val pass count, lower median val one-hot MSE, fixed LR order.

## Results (medians over 3 seeds)

| Model | Val pass | Median val acc | Median test acc k4/L20 | k6/L28 | k8/L36 | Params | Median CPU s | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| ARC_W14 | 0/3 | 0.6074 | 0.5850 | 0.5313 | 0.5303 | 378 | 36.98 | NOT_LEARNED |
| ARC_W28 | 0/3 | 0.6641 | 0.6709 | 0.6035 | 0.5791 | 1,148 | 39.64 | NOT_LEARNED |
| ARC_W56 | 0/3 | 0.7539 | 0.7373 | 0.6553 | 0.6406 | 3,864 | 45.50 | NOT_LEARNED |
| TFKV_D16_LR0003 | 0/3 | 0.5723 | 0.5449 | 0.4902 | 0.4893 | 4,772 | 37.42 | NOT_LEARNED |
| TFKV_D16_LR0010 | 0/3 | 0.5371 | 0.5400 | 0.4697 | 0.4668 | 4,772 | 37.55 | NOT_LEARNED |
| TFKV_D16_LR0030 (selected) | 1/3 | 0.5117 | 0.5039 | 0.4521 | 0.4561 | 4,772 | 37.92 | NOT_LEARNED |

- Frozen gate requires final validation accuracy ≥0.90 on all 3 seeds. No model met it; all six are `NOT_LEARNED`, so overall `H11_STORY_QA_KV_COMPARISON_NOT_SUPPORTED`.
- Validation selection picked `TFKV_D16_LR0030` because seed 2026126301 achieved val accuracy 1.000, with test accuracy k4 1.000 / k6 0.972 / k8 0.886; the other two seeds of that LR stayed near chance (~0.50 test), giving median ~0.50. Thus one seed learned/generalized well, but learning was not reproducible across 3 fresh seeds and no aggregate support is claimed.
- ARC_W56 had the highest ARC median validation accuracy 0.754 (0/3 passes); its test accuracy fell from 0.737 at L20 to 0.641 at L36. Most models were partly above 4-class chance0.25 but never reached gate, indicating substantial optimization/difficulty under one-hot MSE training; this is a negative/unsupported result, not evidence of no possible reasoning capability.
- **Measured memory (batch1):** selected Transformer KV cache 5,120/7,168/9,216 bytes at L20/28/36 (1.8× linear); ARC fixed state 56/112/224 bytes constant. Cached-vs-full logits max abs diff ≤1.79e-7. Implementation-specific tensor bytes only; no wall-clock efficiency proof.

## Verification and artifacts

- Independent verifier `src/h11st_verify.py`: **PASS 6/6** (`experiments/h11_story_qa_v1/verification.json`): 10 pre-run text hashes + dataset SHA256 `a027e482611c37af16ef15346953c8f5b1cd8832ac5e17aa16ee27a8c5b8dbe9`; archive `archive_manifest.csv` 37 files / 451,077 bytes full hashes (data1, records18, checkpoints18); expected 18-run grid all `ok`; checkpoint replay max diff 5.662e-7 ≤1e-5 and accuracy/MSE/params/state/KV cache checks; recomputation of summary, validation-only selection, verdicts, memory comparison and ledger (18 new, prior1,853, cumulative1,871/2,000).
- Code: `src/h11_story_model.py`, `src/h11st_freeze.py`, `src/h11st_runner.py`, `src/h11st_archive_manifest.py`, `src/h11st_verify.py`; config `configs/h11_story_qa_v1.json`; prereg `preregistration/H11_STORY_QA_V1.md`; experiment `experiments/h11_story_qa_v1/`; external archive `~/ARC_Library/ARC_AOS_h11_story_qa_v1` (37 files, manifest committed).
- Limits: synthetic13-token latest-location story-QA toy, 4 persons/places, train L20/test L20/28/36, three ARC widths vs one minimal2-layer relative-bias Transformer size with 3 LR candidates, 3 fresh seeds, CPU only; no natural language, open-domain semantics/reasoning, scaled Transformer, wall-clock efficiency or broad H11/R14/R15/final-target verification.
