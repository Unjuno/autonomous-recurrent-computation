# H11/R14/R15 synthetic story-QA latest-location reasoning with cross-entropy objective v2 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H11_STORY_QA_V2.md`; experiment: `../experiments/h11_story_qa_v2/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H11_STORY_QA_CE_KV_COMPARISON_NOT_SUPPORTED`; all six models `NOT_LEARNED` under frozen 3/3 gate; independent verifier PASS 6/6; new attempts 18; ledger 1,889/2,000 (remaining 111).

New separately preregistered cross-entropy objective intervention following frozen v1's one-hot MSE seed instability. Fresh data seed 2026126400, model seeds 2026126401–6403. Same synthetic bAbI-like latest-location story-QA task (4 persons/places, k facts, latest visit overwrites, question latest place of a person appearing; 4-way classification), train k=4 (L20, 2048), validation k=4 (L20, 512), test k=4/6/8 (L20/28/36, 1024 each), 5000 updates, batch64, clip1.0, CPU single thread; 18 runs all `ok`.

- ARC fixed-state `StoryRNN` widths14/28/56, lr0.003, params378/1148/3864, state bytes56/112/224.
- Transformer `StoryTransformerClassifier` 2-layer d16/nhead2/ff32 relative-bias max_rel8, 4-class head, params4772, real KV cache, LR {0.0003,0.001,0.003}; validation-only selection by highest val pass count, lower median val cross-entropy, fixed LR order.

## Results (medians over 3 seeds)

| Model | Val pass | Median val acc | Median val CE | Test acc k4/L20 | k6/L28 | k8/L36 | Params | Median CPU s | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ARC_W14 | 0/3 | 0.5449 | 1.0399 | 0.5342 | 0.4414 | 0.4561 | 378 | 36.88 | NOT_LEARNED |
| ARC_W28 | 0/3 | 0.5273 | 1.0994 | 0.5400 | 0.4648 | 0.4697 | 1,148 | 39.50 | NOT_LEARNED |
| ARC_W56 | 0/3 | 0.5645 | 1.0990 | 0.5381 | 0.4697 | 0.4844 | 3,864 | 45.55 | NOT_LEARNED |
| TFKV_D16_LR0003 | 0/3 | 0.5410 | 0.9238 | 0.5303 | 0.4561 | 0.4570 | 4,772 | 37.67 | NOT_LEARNED |
| TFKV_D16_LR0010 | 0/3 | 0.5391 | 1.0114 | 0.5078 | 0.4463 | 0.4385 | 4,772 | 37.42 | NOT_LEARNED |
| TFKV_D16_LR0030 (selected) | 2/3 | 1.0000 | 0.00206 | 0.9990 | 0.9629 | 0.8369 | 4,772 | 37.52 | NOT_LEARNED |

- Gate requires final validation accuracy ≥0.90 on all 3 seeds. No model met 3/3; all are `NOT_LEARNED`, overall `H11_STORY_QA_CE_KV_COMPARISON_NOT_SUPPORTED`.
- Selected TFKV_D16_LR0030 had 2/3 seeds succeed strongly: seed2026126401 val1.000/CE0.002, test k4 .999 / k6 .963 / k8 .837; seed2026126403 val1.000/CE0.000, test k4 1.000 / k6 .990 / k8 .900. Seed2026126402 failed (val.455/CE1.500, test k4 .504/k6 .397/k8 .396). The median test accuracy shown above ignores the failed seed by taking median; by frozen 3/3 validation criterion the model remains NOT_LEARNED and no support is claimed. Descriptive cross-study note: this is 2/3 seeds succeeding vs 1/3 in separately frozen MSE v1, so CE improved Transformer seed success but did not eliminate instability.
- ARC under cross-entropy remained near 4-class chance (test medians .44–.54), 0/3 validation passes at every width; CE did not stabilize fixed-state ARC on this task. Because no ARC width was SUPPORTED, overall criterion also fails.
- **Measured memory (batch1):** selected Transformer KV cache 5,120/7,168/9,216 bytes at L20/28/36 (1.8× linear); ARC state 56/112/224 bytes constant; cached-vs-full logits max abs diff 7.629e-6.

## Verification and artifacts

- Independent verifier `src/h11sq2_verify.py`: **PASS 6/6** (`experiments/h11_story_qa_v2/verification.json`): 10 pre-run text hashes + dataset SHA256 `9fefa2ce771f91274ed0e24c55d947a68a0fd611fb0bc8d617abe7c720263569`; archive `archive_manifest.csv` 37 files / 451,367 bytes full hashes; 18-run grid all `ok`; replay max diff 7.629e-6 ≤1e-5 with accuracy/CE/params/state/KV cache checks; summary, validation-only selection, verdicts, memory comparison and ledger (18 new, prior1,871, cumulative1,889/2,000) recomputed.
- Code: `src/h11sq2_freeze.py`, `src/h11sq2_runner.py`, `src/h11sq2_archive_manifest.py`, `src/h11sq2_verify.py`; reused frozen `src/h11_story_model.py`/`h11_kv_transformer_model.py`/`h11_assoc_model.py`; config `configs/h11_story_qa_v2.json`; prereg `preregistration/H11_STORY_QA_V2.md`; experiment `experiments/h11_story_qa_v2/`; external archive `~/ARC_Library/ARC_AOS_h11_story_qa_v2` (37 files, manifest committed).
- Limits: synthetic13-token latest-location story-QA toy, 4 persons/places, train L20/test L20/28/36, ARC widths14/28/56 vs one minimal2-layer relative-bias Transformer size with 3 LR candidates, cross-entropy objective, 3 fresh seeds, CPU only; no natural language, open-domain semantics/reasoning, scaled Transformer, wall-clock efficiency or broad H11/R14/R15/final-target verification.
