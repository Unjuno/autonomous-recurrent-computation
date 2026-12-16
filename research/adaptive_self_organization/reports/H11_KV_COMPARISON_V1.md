# H11/R14/R15 fixed-state ARC vs causal Transformer KV-cache comparison v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H11_KV_COMPARISON_V1.md`; experiment: `../experiments/h11_kv_comparison_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H11_MARKOV_KV_COMPARISON_NOT_SUPPORTED`; model verdicts ARC_W14 SUPPORTED, ARC_W28 SUPPORTED, TRANSFORMER_LM_D16 NOT_SUPPORTED; verifier v2 PASS 6/6; new attempts 9; ledger 1,550/2000 (remaining 450).

Fresh data seed 2026125100, model seeds 2026125101–5103; deterministic 4-token order-2 Markov table `T=[[2,0,3,1],[3,2,0,1],[1,3,2,0],[0,1,3,2]]`; train length8, test lengths 8/16/32/64/128; 5000 updates, batch64, Adam lr0.003, CPU single thread. Models: ARC fixed-state MarkovTokenRNN widths14/28 (252/896 params) and minimal causal Transformer LM (2 layers, d_model16, nhead2, ff32, learned relative-position bias max_rel8, no absolute positional embedding, real incremental KV cache, 4628 params). 3 models ×3 seeds=9 runs all `ok`.

## Results (median test accuracy; val pass all 3/3)

| Model | L8 | L16 | L32 | L64 | L128 | Verdict |
|---|---:|---:|---:|---:|---:|---|
| ARC_W14 | 0.9893 | 0.9950 | 0.9976 | 0.9991 | 0.9994 | SUPPORTED |
| ARC_W28 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | SUPPORTED |
| TRANSFORMER_LM_D16 | 1.0000 | 0.9426 | 0.8868 | 0.7925 | 0.7348 | NOT_SUPPORTED |

- Prereg thresholds L16≥0.90, L32≥0.85, L64≥0.80, L128≥0.75: both ARC widths learned and met all thresholds; Transformer learned (val 1.0 all seeds) and met L16/L32 but missed L64 (0.7925<0.80) and L128 (0.7348<0.75) → NOT_SUPPORTED. Overall requires Transformer SUPPORTED and at least one ARC width SUPPORTED → `H11_MARKOV_KV_COMPARISON_NOT_SUPPORTED`.
- **Measured memory (actual tensors, batch1 per sequence):** ARC fixed state bytes 56 (W14) /112 (W28) independent of L; Transformer incremental KV cache bytes 2,048 at L8, 4,096 at L16, 8,192 at L32, 16,384 at L64, 32,768 at L128 (16× linear over 16× length; cached-vs-full logits max diff 1.3e-6). These are implementation-specific tensor bytes, not system-level wall-clock/memory-efficiency proof; Transformer has more parameters (4628 vs 252/896) and slightly lower median CPU (24.13 s vs 26.22/27.48 s).
- Verifier v2 PASS 6/6: pre-run 9 hashes + dataset SHA `c35b8e4da66bd867f3faa9ecce77ba69d77e11e35d8d0f427822db0f17869de9`; 19-file archive/165,045 bytes full hash; 9-run grid/records; checkpoint accuracy/MSE and KV-cache bytes/cached-logit replay max abs diff 1.31e-6 (≤1e-5; accuracy/MSE tolerance1e-6); summary/memory/verdict/ledger recomputed. Verifier v1 crashed before writing verification because of a leftover `int(rec["memory"]["state_bytes"])` call on TF records where state_bytes is None; preserved in `attempt_verify_v1_error.txt`, frozen v1 unchanged, v2 removes that line and additionally checks TF state_bytes is None. No training failure occurred.
- Limits: deterministic 4-token order-2 Markov toy, one minimal Transformer size/relative-bias/LR setting, two small ARC widths, 3 fresh seeds, CPU only; no natural language, semantics, reasoning, standard/scaled Transformer, arbitrary long-range dependency, GPU/FLOP matching, wall-clock speedup or parameter-efficiency claim, and no broad H11/R14/R15/final-target verification. Negative Transformer result does not rule out larger/tuned Transformer LMs.
