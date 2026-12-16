# H11/R14/R15 subject-agreement long-context recall with tuned KV-cache Transformer v1

Status: **COMPLETE — `H11_AGREEMENT_KV_COMPARISON_NOT_SUPPORTED`; ARC_W14/W28 NOT_SUPPORTED; selected TFKV_D16_LR0003 NOT_SUPPORTED (LR0010/LR0030 SUPPORTED descriptively); verifier PASS 6/6.** New learning attempts **15**; ledger **1,676/2000** (remaining 324).

Fresh data seed 2026125600, model seeds 2026125601–5603. Vocab10: subject tokens0..3, fillers4..7, SUBJ_MARK=8, VERB_MARK=9. Sequence length L: `[SUBJ_MARK,S,fillers(L-3),VERB_MARK]`, target at final position is subject class S. Train L=8, test L=8/16/32/64; 5000 updates, batch64, Adam lr0.003 (ARC) / LR grid (TF), CPU single thread; 5 models ×3 seeds=15 runs all `ok`. Models: ARC fixed-state MarkovTokenRNN widths14/28 (params336/1064, no KV cache); minimal 2-layer causal Transformer d16/nhead2/ff32 relative bias max_rel8, vocab10 embedding + 4-class value head (params4724, real incremental KV cache) with LR {0.0003,0.001,0.003}.

| Model | Val pass | L8 | L16 | L32 | L64 | Verdict | CPU s |
|---|---:|---:|---:|---:|---:|---|---:|
| ARC_W14 | 3/3 | 1.000 | 0.528 | 0.488 | 0.486 | NOT_SUPPORTED | 26.03 |
| ARC_W28 | 3/3 | 1.000 | 0.509 | 0.514 | 0.500 | NOT_SUPPORTED | 27.20 |
| TFKV_D16_LR0003 (selected) | 3/3 | 1.000 | 1.000 | 1.000 | 0.767 | NOT_SUPPORTED | 23.75 |
| TFKV_D16_LR0010 | 3/3 | 1.000 | 1.000 | 1.000 | 1.000 | SUPPORTED* | 23.89 |
| TFKV_D16_LR0030 | 3/3 | 1.000 | 1.000 | 1.000 | 1.000 | SUPPORTED* | 23.73 |

*Prereg validation selection: all TF LRs tied on val pass3/3 and val acc1.0, so fixed config order chose LR0003; selected model misses L64 threshold .80 (median .767) → overall NOT_SUPPORTED (ARC widths also fail length thresholds). LR0010/LR0030 meet all test thresholds descriptively but were not validation-selected; rule unchanged. Verifier PASS 6/6 (10 pre-run hashes+dataset SHA `f5782dfb…`, 31-file archive/412,513 bytes, 15 runs, checkpoint/KV replay max diff3.58e-7 within1e-5, summary/memory/selected/verdict/ledger recomputed). Measured tensors: ARC state56/112 bytes constant; selected TF KV cache2,048(L8)/4,096(L16)/8,192(L32)/16,384(L64) bytes, 8× linear. Limits: synthetic10-token agreement toy, one minimal 2-layer relative-bias Transformer, 3 LR candidates, two ARC widths, 3 seeds, CPU only; no natural language/semantics/reasoning/wall-clock efficiency/scaled Transformer or broad H11/R14/R15/final-target claim.
