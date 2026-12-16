# H11/R14/R15 ARC vs causal Transformer KV-cache comparison v1

Status: **COMPLETE — `H11_MARKOV_KV_COMPARISON_NOT_SUPPORTED`; ARC_W14 SUPPORTED, ARC_W28 SUPPORTED, TRANSFORMER_LM_D16 NOT_SUPPORTED; verifier v2 PASS 6/6.** New learning attempts **9**; ledger **1,550/2000** (remaining 450).

Fresh data seed 2026125100, model seeds 2026125101–5103; deterministic 4-token order-2 Markov next-token task, train length8, test lengths 8/16/32/64/128; 5000 updates, batch64, Adam lr0.003, CPU single thread; 3 models ×3 seeds=9 runs all `ok`. Models: ARC fixed-state MarkovTokenRNN widths14/28 (252/896 params); minimal 2-layer causal Transformer LM d_model16 nhead2 ff32 with learned relative-position bias (max_rel8), no absolute positional embedding, and real incremental KV cache (4628 params).

| Model | Val pass | L8 | L16 | L32 | L64 | L128 | Verdict | CPU s |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| ARC_W14 | 3/3 | 0.9893 | 0.9950 | 0.9976 | 0.9991 | 0.9994 | SUPPORTED | 26.22 |
| ARC_W28 | 3/3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | SUPPORTED | 27.48 |
| TRANSFORMER_LM_D16 | 3/3 | 1.0000 | 0.9426 | 0.8868 | 0.7925 | 0.7348 | NOT_SUPPORTED | 24.13 |

Transformer misses prereg thresholds at L64 (0.7925<0.80) and L128 (0.7348<0.75); overall requires Transformer SUPPORTED and ≥1 ARC width SUPPORTED, so NOT_SUPPORTED. Measured memory: ARC state bytes per sequence 56 (W14)/112 (W28) constant across L; real Transformer KV cache bytes 2,048 (L8)/4,096/8,192/16,384/32,768 (L128), 16× linear growth, cached-vs-full logits max diff ~1.3e-6. Limits: deterministic 4-token toy, one minimal Transformer size/relative bias/lr, CPU only; measured tensor bytes specific to implementations, no wall-clock efficiency/scaled Transformer/natural-language/semantics or broad H11/R14/R15/final-target claim. Verifier v2 PASS 6/6 (9 hashes+dataset SHA `c35b8e4d…`, 19-file archive/165,045 bytes, 9 runs, checkpoint/KV-cache replay max diff 1.31e-6 within 1e-5, summary/memory/verdict/ledger recomputed); v1 failed on erroneous `int(None)` state_bytes line for TF (`attempt_verify_v1_error.txt`), frozen v1 unchanged.
