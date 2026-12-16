# H11/R14/R15 synthetic syntax agreement classification with tuned KV-cache Transformer v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H11_GRAMMAR_V1.md`; experiment: `../experiments/h11_grammar_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H11_GRAMMAR_KV_COMPARISON_NOT_SUPPORTED`; model verdicts ARC_W14 NOT_SUPPORTED, ARC_W28 SUPPORTED, selected TFKV_D16_LR0010 NOT_SUPPORTED, TFKV_D16_LR0030 SUPPORTED; verifier v2 PASS 6/6; new attempts 12; ledger 1,781/2000 (remaining 219).

Fresh data seed2026126100, model seeds2026126101–6103; vocab7 synthetic subject-verb agreement grammar with k relative clauses, sentence length4k+4; train k=2 (L12), test k=2/4/6 (L12/20/28); 5000 updates batch64 CPU single thread. Models: ARC BinaryTokenRNN widths14/28 (params294/980); minimal 2-layer causal Transformer d16/nhead2/ff32 relative bias max_rel8 with 2-class head (params4642, real KV cache) LR {0.001,0.003}; 4 models×3 seeds=12 runs all `ok`.

## Results (median test accuracy; all models val pass3/3, val acc1.0)

| Model | k2 L12 | k4 L20 | k6 L28 | Verdict |
|---|---:|---:|---:|---|
| ARC_W14 | 1.000 | 0.6153 | 0.9336 | NOT_SUPPORTED |
| ARC_W28 | 1.000 | 0.9590 | 0.8965 | SUPPORTED |
| TFKV_D16_LR0010 (validation-selected) | 1.000 | 1.000 | 0.7480 | NOT_SUPPORTED |
| TFKV_D16_LR0030 | 1.000 | 0.8760 | 0.7500 | SUPPORTED (descriptive) |

- Thresholds k4/L20≥0.80, k6/L28≥0.75. ARC_W28 meets both; ARC_W14 fails L20 .6153. Transformer LRs tied on validation (pass3/3, acc1.0), fixed order selected LR0010, which misses L28 .7480<.75 → selected NOT_SUPPORTED. LR0030 meets thresholds descriptively but was not selected. Overall requires selected TF SUPPORTED and ≥1 ARC supported → **`H11_GRAMMAR_KV_COMPARISON_NOT_SUPPORTED`** under frozen rule.
- Nuance: on this synthetic grammar classification toy, larger fixed-state ARC (width28) itself achieved the preregistered length-generalization criterion; the selected KV Transformer missed by .002 on L28, while the other LR met it. Validation-tie sensitivity again determined the prereg verdict.
- **Measured memory (batch1):** ARC fixed state56(W14)/112(W28) bytes constant; Transformer KV cache3,072(L12),5,120(L20),7,168(L28) bytes, 2.333× linear over length12→28; cached-vs-full logits max diff4.77e-7. Implementation-specific bytes, not wall-clock/memory-efficiency proof.
- Verifier v2 PASS 6/6: pre-run10 hashes + dataset SHA `47988b39d76137742f73264c70dafdfb3a65879a5df5dfd6051b181e54476196` (full `47988b39d76137742f73264c70dafdfb3a65879a5df5dfd6051b181e54476196`? see manifest), 26-file archive/281,666 bytes full hash (includes preserved failed_attempt1 checkpoint), 12-run grid/records, accuracy/MSE/params/KV cache replay max diff4.77e-7 (≤1e-5; accuracy/MSE tolerance1e-6), summary/memory/selection/verdict/ledger recomputed.
- Preserved failure: attempt1 frozen runner crashed after 6 ARC runs and one Transformer training checkpoint (no record) due redundant `[:,-1,:]` slice on 2D cached logits (`attempt1_runner_error.txt`); stray checkpoint moved to external `failed_attempt1/` and preserved; frozen v1 unchanged; v2 runner/verifier fixed slice, reused 6 ARC records and trained 6 Transformer records, planned12 total.
- Limits: synthetic7-token grammar agreement toy, trainL12/testL12/20/28, two small ARC widths, one minimal2-layer Transformer size/2 LRs, 3 seeds, CPU only; no natural language/semantics/reasoning/scaled Transformer/wall-clock efficiency or broad H11/R14/R15/final-target claim.
