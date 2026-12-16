# H11/R14/R15 subject-agreement long-context recall with tuned KV-cache Transformer v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H11_AGREEMENT_V1.md`; experiment: `../experiments/h11_agreement_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H11_AGREEMENT_KV_COMPARISON_NOT_SUPPORTED`; model verdicts ARC_W14 NOT_SUPPORTED, ARC_W28 NOT_SUPPORTED, selected TFKV_D16_LR0003 NOT_SUPPORTED, TFKV_D16_LR0010 SUPPORTED, TFKV_D16_LR0030 SUPPORTED; verifier PASS 6/6; new attempts 15; ledger 1,676/2000 (remaining 324).

Fresh data seed 2026125600, model seeds 2026125601–5603; vocab10: subject tokens0..3, fillers4..7, SUBJ_MARK8, VERB_MARK9; sequence length L `[SUBJ_MARK,S, L-3 fillers, VERB_MARK]`, target final-position subject class S; train2048/val512 at L=8, test1024 per L=8/16/32/64; 5000 updates, batch64, CPU single thread. Models: ARC fixed-state MarkovTokenRNN widths14/28 (params336/1064) and minimal 2-layer causal Transformer d16/nhead2/ff32 relative-bias max_rel8 vocab10+4-class head (params4724, real incremental KV cache) with LR grid {0.0003,0.001,0.003}; 5 models ×3 seeds=15 runs all `ok`.

## Results (median test accuracy; val pass all3/3, val median1.0)

| Model | L8 | L16 | L32 | L64 | Verdict |
|---|---:|---:|---:|---:|---|
| ARC_W14 | 1.000 | 0.5283 | 0.4883 | 0.4863 | NOT_SUPPORTED |
| ARC_W28 | 1.000 | 0.5088 | 0.5137 | 0.5000 | NOT_SUPPORTED |
| TFKV_D16_LR0003 (validation-selected) | 1.000 | 1.000 | 1.000 | 0.7666 | NOT_SUPPORTED |
| TFKV_D16_LR0010 | 1.000 | 1.000 | 1.000 | 1.000 | SUPPORTED (descriptive) |
| TFKV_D16_LR0030 | 1.000 | 1.000 | 1.000 | 1.000 | SUPPORTED (descriptive) |

- All models learned train L8 (val1.0 all seeds). ARC widths failed length thresholds (L16/L32/L64 ~0.49–0.53) → NOT_SUPPORTED. All Transformer LR candidates tied on validation (pass3/3, acc1.0), so fixed config-order tie-break selected **LR0003**; selected model median L64 .7666 < prereg .80 → NOT_SUPPORTED. Overall requires selected TF SUPPORTED and at least one ARC width SUPPORTED → **`H11_AGREEMENT_KV_COMPARISON_NOT_SUPPORTED`**.
- Important nuance: LR0010 and LR0030 achieve L16/L32/L64 median1.0 and would satisfy all test thresholds, but validation-only rule could not distinguish the tied LRs and picked LR0003 by config order; frozen verdict follows the rule. This shows validation-tie sensitivity in tiny pilots and is reported transparently without changing verdicts.
- **Measured memory (batch1):** ARC fixed state56 bytes(W14)/112 bytes(W28) constant over L; selected Transformer KV cache2,048 bytes(L8),4,096(L16),8,192(L32),16,384(L64) — 8× linear over length8→64; cached-vs-full logits max diff3.58e-7. Implementation-specific bytes; not wall-clock/memory-efficiency proof.
- Verifier PASS 6/6: pre-run10 hashes + dataset SHA `f5782dfb71488387620549742dce7e52f1beeea80dc51151e38adaebddde39e6`; 31-file archive/412,513 bytes full hash; 15-run grid/records; checkpoint accuracy/MSE, params, KV-cache bytes and cached-logit replay max diff3.58e-7 (≤1e-5; accuracy/MSE tolerance1e-6); summary/memory/selection/verdict/ledger recomputed. No failure occurred.
- Limits: synthetic10-token subject-agreement retention toy, train L8/test L8–64, two ARC widths, one minimal 2-layer relative-bias Transformer architecture with 3 LR candidates, 3 seeds, CPU only; no natural language, semantics, reasoning, larger/tuned Transformer, GPU/FLOP matching, wall-clock speedup/efficiency superiority or broad H11/R14/R15/final-target claim.
