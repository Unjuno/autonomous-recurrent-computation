# H11/R14/R15 in-context associative key-value recall with KV-cache comparison v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H11_ASSOC_KV_V1.md`; experiment: `../experiments/h11_assoc_kv_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H11_ASSOC_KV_COMPARISON_NOT_SUPPORTED`; model verdicts ARC_W14 NOT_LEARNED, ARC_W28 NOT_LEARNED, TRANSFORMER_KV_D16 NOT_SUPPORTED; verifier PASS 6/6; new attempts 9; ledger 1,577/2000 (remaining 423).

Fresh data seed 2026125300, model seeds 2026125301–5303; vocab21 (keys0..15, values16..19, query marker20); sequence `[k1,v1,...,kK,vK,QUERY,q]` length2K+2, distinct keys, random values; target = value class paired with query key q. Train 2048/val512 K=2 (length6), test1024 per K=2/4/8/16 (length6/10/18/34); 5000 updates, batch64, Adam lr0.003, CPU single thread. Models: ARC fixed-state MarkovTokenRNN widths14/28 (params490/1372) and minimal 2-layer causal Transformer LM d16/nhead2/ff32 relative-bias max_rel8, token vocab21, 4-class value head (4900 params, real incremental KV cache). 3 models ×3 seeds=9 runs all `ok`.

## Results (median test accuracy; val pass counts)

| Model | Val pass | Val acc median | K2 (L6) | K4 (L10) | K8 (L18) | K16 (L34) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| ARC_W14 | 0/3 | 0.670 | 0.6338 | 0.4590 | 0.3662 | 0.2725 | NOT_LEARNED |
| ARC_W28 | 0/3 | 0.670 | 0.6426 | 0.4258 | 0.3477 | 0.2695 | NOT_LEARNED |
| TRANSFORMER_KV_D16 | 3/3 | 1.000 | 0.9990 | 0.9697 | 0.7031 | 0.4971 | NOT_SUPPORTED |

- Prereg gate val>=0.90 and thresholds K4>=0.90,K8>=0.85,K16>=0.80: ARC widths val ~0.67 at both widths → NOT_LEARNED. Transformer val1.0 and K4 .9697 pass, but K8 .7031<.85 and K16 .4971<.80 → NOT_SUPPORTED. Overall requires Transformer SUPPORTED and at least one ARC width SUPPORTED → `H11_ASSOC_KV_COMPARISON_NOT_SUPPORTED`.
- Attention/KV helps this toy relative to ARC (Transformer K2/K4 near ceiling while ARC below gate; Transformer above chance at K8/K16 but degrades), showing a narrow capacity/attention advantage on associative recall, but even the Transformer fails prereg length-generalization thresholds at larger K. No natural-language/semantic/general KV-cache superiority conclusion.
- **Measured memory (batch1 tensors):** ARC fixed state 56 bytes (W14)/112 bytes (W28) constant; Transformer KV cache 1,536 bytes (K2/L6), 2,560 (K4/L10), 4,608 (K8/L18), 8,704 (K16/L34), 5.667× linear over 5.667× length; cached-vs-full logits max diff 1.85e-6. Implementation-specific bytes, not wall-clock/memory-efficiency proof.
- Verifier PASS 6/6: pre-run 10 hashes + dataset SHA `0e9fb8c2ccf33beb07396839a1b71099a590860f8529359f9540585f7b64de72`; 19-file archive/220,936 bytes full hash; 9-run grid/records; checkpoint accuracy/MSE, params, KV-cache bytes and cached-logit replay max diff 1.85e-6 (≤1e-5; accuracy/MSE tolerance1e-6); summary/memory/verdict/ledger recomputed. No failure occurred.
- Limits: synthetic16-key/4-value associative recall toy, one minimal 2-layer Transformer size/relative-bias/LR, two small ARC widths, 3 fresh seeds, max K16/length34, CPU only; no natural language, semantics, reasoning, larger/tuned Transformer, GPU/FLOP matching, wall-clock speedup, efficiency superiority, or broad H11/R14/R15/final-target claim.
