# H11/R14/R15 fixed-state ARC vs causal Transformer KV-cache comparison v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered bounded pilot. Bounded new learning attempts **9** (3 models × 3
fresh seeds); ledger 1,541 -> **1,550/2,000** (remaining 450).

## Scope

Direct empirical comparison on the deterministic 4-token order-2 Markov
next-token task (same finite-state rule as `h11_markov_v1`, fresh seeds):
fixed-state ARC token-I/O models (widths14/28, no KV cache) versus a minimal
causal Transformer LM with learned relative-position bias and a real
incremental KV cache (2 layers, d_model16, nhead2, ff32, max relative distance
8, no absolute positional embedding; not a tuned/full modern LLM). Measure
next-token accuracy from train length8 to test lengths8/16/32/64/128 and
actual per-sequence KV-cache tensor bytes vs fixed state bytes. This is a
synthetic finite-state language-like task, not natural language/semantics and
not a wall-clock efficiency or scaling-law study.

## Frozen design

- Fresh data seed `2026125100`; fresh model seeds `2026125101..5103`; vocab4;
  fixed deterministic transition table
  `T=[[2,0,3,1],[3,2,0,1],[1,3,2,0],[0,1,3,2]]`; sequences start with uniform
  first two tokens then `token_i=T[token_{i-2},token_{i-1}]`. Train 2048 at
  L=8, validation 512 at L=8, test 1024 per length L in [8,16,32,64,128];
  dataset raw SHA256 in pre-run manifest.
- Models (3×3=9 runs), evaluated identically on positions t=1..L-2 predicting
  tokens2..L-1:
  - `ARC_W14`, `ARC_W28`: existing `MarkovTokenRNN` fixed-state model
    (W width² + learned token embedding E 4×width; fixed 4-class readout pairs;
    params252/896), 5000 updates, batch64, Adam lr0.003, clip1.0, CPU single
    thread.
  - `TRANSFORMER_LM_D16`: causal Transformer above, learned token embedding +
    2 pre-LN relative-bias attention/MLP blocks + final LN + linear vocab head;
    5000 updates, batch64, Adam lr0.003, clip1.0, CPU single thread.
- Training loss MSE between logits and one-hot target token; validation every
  500; gate validation accuracy >=0.90. Checkpoints/records external; archive
  manifest hashes all files. Independent verifier replays all 9 checkpoints,
  accuracy/MSE at all lengths, params/MAC-independent metrics, KV-cache tensor
  bytes at each test length via the real cached forward, and verdicts/ledger.
- **KV cache measurement:** after training, for each test length the
  Transformer forward with incremental KV cache is run on one test sequence
  (batch1) under `no_grad`; record sum of actual cached K,V tensor bytes across
  layers (`kv_cache_bytes_by_length`) and confirm cached logits match the
  full forward on that sequence within 1e-5. ARC fixed-state hidden tensor
  bytes per sequence recorded as `state_bytes` (width×4 for float32 hidden
  state; no KV cache).
- **Verdicts (fixed):** per model, learned iff all 3 seeds final val accuracy
  >=0.90. If learned, `SUPPORTED` iff median test accuracy meets all thresholds
  L16>=0.90, L32>=0.85, L64>=0.80, L128>=0.75; else `NOT_SUPPORTED`; if not
  learned, `NOT_LEARNED`. Overall
  `H11_MARKOV_KV_COMPARISON_SUPPORTED` iff Transformer is SUPPORTED and at
  least one ARC width is SUPPORTED; else `H11_MARKOV_KV_COMPARISON_NOT_SUPPORTED`.
  Report all models, accuracy, params, CPU, measured bytes; no outcome threshold
  changes.

## Limits

Deterministic 4-token order-2 finite-state toy, one relative-bias Transformer
size, two small ARC widths, 3 fresh seeds, 5000 updates, CPU only;
no natural language, semantics, reasoning, standard scaled Transformer, long
arbitrary dependencies, GPU/FLOP matching, wall-clock speedup, memory-efficiency
superiority, or broad H11/R14/R15/final-target claim. Measured tensor bytes are
for these specific implementations and do not alone establish system-level
efficiency. Remaining 450/2000 attempts.

## Artifacts

`src/h11_kv_transformer_model.py`, `src/h11kv_freeze.py`,
`src/h11kv_runner.py`, `src/h11kv_archive_manifest.py`, `src/h11kv_verify.py`,
config `configs/h11_kv_comparison_v1.json`,
`experiments/h11_kv_comparison_v1/`, `reports/H11_KV_COMPARISON_V1.md`.
