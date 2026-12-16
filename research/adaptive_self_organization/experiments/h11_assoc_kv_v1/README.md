# H11/R14/R15 in-context associative key-value recall with KV-cache comparison v1

Status: **COMPLETE — `H11_ASSOC_KV_COMPARISON_NOT_SUPPORTED`; ARC_W14 NOT_LEARNED, ARC_W28 NOT_LEARNED, TRANSFORMER_KV_D16 NOT_SUPPORTED; verifier PASS 6/6.** New learning attempts **9**; ledger **1,577/2000** (remaining 423).

Fresh data seed 2026125300, model seeds 2026125301–5303. Vocabulary21 (16 keys0..15, 4 values16..19, query marker20). Sequence `[k1,v1,...,kK,vK,QUERY,q]` length2K+2 with distinct keys and query key q; target value class paired with q. Train K=2 (length6), test K=2/4/8/16 (length6/10/18/34); 5000 updates, batch64, Adam lr0.003, CPU single thread; 3 models ×3 seeds=9 runs all `ok`. Models: ARC fixed-state MarkovTokenRNN widths14/28 (params490/1372, no KV cache); minimal 2-layer causal Transformer LM d16/nhead2/ff32 relative bias max_rel8 with token vocab21 and 4-class value head (4900 params, real incremental KV cache).

| Model | Val pass | K2 | K4 | K8 | K16 | Verdict | CPU s |
|---|---:|---:|---:|---:|---:|---|---:|
| ARC_W14 | 0/3 | 0.6338 | 0.4590 | 0.3662 | 0.2725 | NOT_LEARNED | 20.47 |
| ARC_W28 | 0/3 | 0.6426 | 0.4258 | 0.3477 | 0.2695 | NOT_LEARNED | 21.31 |
| TRANSFORMER_KV_D16 | 3/3 | 0.9990 | 0.9697 | 0.7031 | 0.4971 | NOT_SUPPORTED | 23.97 |

ARC val median 0.670 (<0.90 gate) at both widths; Transformer learned K=2 val1.0 and generalized well to K=4 but dropped below thresholds at K=8 (.703<.85) and K=16 (.497<.80). Overall requires Transformer SUPPORTED and ≥1 ARC width SUPPORTED → NOT_SUPPORTED. Measured tensors: ARC state 56/112 bytes constant; Transformer KV cache bytes K2 1,536 / K4 2,560 / K8 4,608 / K16 8,704 (length6→34, 5.67× linear), cached-vs-full logits max diff ~1.85e-6. Verifier PASS 6/6 (10 pre-run hashes+dataset SHA `0e9fb8c2…`, 19-file archive/220,936 bytes, 9 runs, quality/KV-cache replay max diff 1.85e-6 within 1e-5, summary/memory/verdict/ledger recomputed). Limits: synthetic16-key/4-value associative recall toy, one minimal Transformer size/LR, two small ARC widths, CPU only; no natural language/semantics/reasoning/wall-clock efficiency/scaled Transformer or broad H11/R14/R15/final-target claim.
