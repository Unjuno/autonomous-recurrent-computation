# H11/R14/R15 in-context associative key-value recall with KV-cache comparison v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered bounded pilot. Bounded new learning attempts **9** (3 models × 3
fresh seeds); ledger 1,568 -> **1,577/2,000** (remaining 423).

## Scope

A more natural-language-like long-context toy than the order-2 Markov task:
in-context associative key-value recall. Vocabulary 21: 16 key tokens0..15,
4 value tokens16..19, query marker20. A sequence is
`[k1,v1,...,kK,vK, QUERY_MARKER, q]` of length 2K+2 with K distinct keys,
uniform random values in {16..19}, and query key q one of the K keys; target is
the 4-class value class paired with q. Train K=2 (length6); test K=2,4,8,16
(lengths6,10,18,34). Compare fixed-state ARC token-I/O (widths14/28, no KV
cache) vs a minimal causal Transformer LM with learned relative-position bias
and real incremental KV cache, measuring accuracy and actual tensor bytes.
Tiny synthetic associative-recall toy; not natural language, semantics,
reasoning, or a scaled/tuned LLM comparison.

## Frozen design

- Fresh data seed `2026125300`; fresh model seeds `2026125301..5303`; train
  2048/val512 at K=2 (length6); test 1024 each K in [2,4,8,16]; exact
  deterministic generation by NumPy default_rng(data_seed); dataset raw SHA256
  in pre-run manifest.
- Models (3×3=9 runs), evaluated on logits at final position (after consuming
  query key q) against one-hot target value class; MSE loss:
  - `ARC_W14`, `ARC_W28`: existing `MarkovTokenRNN` with vocab21 (dense W
    width² + learned token embedding E 21×width; fixed 4-class readout pairs;
    params490/1372), 5000 updates, batch64, Adam lr0.003, clip1.0, CPU single
    thread.
  - `TRANSFORMER_KV_D16`: existing minimal causal Transformer LM (vocab21;
    learned token embedding d_model16, 2 pre-LN relative-position-bias
    attention/MLP blocks nhead2 ff32 max_rel8, no absolute positional
    encoding, final LN, linear 4-class head; params recorded exactly; real
    incremental KV cache), 5000 updates, batch64, Adam lr0.003, clip1.0, CPU.
- Validation every 500; gate validation accuracy>=0.90. Checkpoints/records
  external with archive manifest; independent verifier replays all 9
  checkpoints, accuracy/MSE at all K, params, KV-cache tensor bytes via real
  cached forward at each test K (batch1 one sequence; cached vs full logits
  max diff ≤1e-5), fixed ARC state bytes width×4, verdicts/ledger.
- **Verdicts (fixed):** per model, learned iff all 3 seeds final val accuracy
  >=0.90. If learned, `SUPPORTED` iff median test accuracy meets all
  thresholds K4>=0.90, K8>=0.85, K16>=0.80; else `NOT_SUPPORTED`; if not
  learned, `NOT_LEARNED`. Overall
  `H11_ASSOC_KV_COMPARISON_SUPPORTED` iff Transformer model is SUPPORTED and
  at least one ARC width is SUPPORTED; else
  `H11_ASSOC_KV_COMPARISON_NOT_SUPPORTED`. Report all metrics/bytes; no
  threshold changes after outcomes.

## Limits

Synthetic 16-key/4-value associative recall, one minimal 2-layer relative-bias
Transformer size/LR and two small ARC widths, 3 fresh seeds, max K16/length34,
CPU only; measured tensor bytes implementation-specific, no wall-clock
speedup/efficiency or scaled Transformer/natural-language/semantics/reasoning
claim; broad H11/R14/R15/final targets remain NOT_VERIFIED. Remaining 423/2000
attempts.

## Artifacts

`src/h11_assoc_model.py`, `src/h11a_freeze.py`, `src/h11a_runner.py`, `src/h11a_archive_manifest.py`,
`src/h11a_verify.py`, config `configs/h11_assoc_kv_v1.json`,
`experiments/h11_assoc_kv_v1/`, `reports/H11_ASSOC_KV_V1.md`.
