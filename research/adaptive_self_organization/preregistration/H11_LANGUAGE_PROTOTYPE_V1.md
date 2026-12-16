# H11/R14/R15 tiny language/token-I/O prototype v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered L-series prototype. Bounded new learning attempts **12**
(2 tasks × 2 widths × 3 fresh seeds); ledger 1,433 -> **1,445/2,000**
(remaining 555).

## Scope

Two synthetic language-like fixed-state token-I/O tasks probing context memory
and formal structure without a KV cache or learned output head:

1. **ASSOC_RECALL**: vocabulary 68 (64 distinct key tokens 0..63, 4 value
   tokens 64..67). A sequence has K distinct key-value pairs then a query key:
   `[k1, v1, ..., kK, vK, q]`, length `2K+1`; target is the value paired with
   query key q (4 classes). Train K=3 (L=7); test K=3,7,15,31,63
   (L=7,15,31,63,127). This is in-context associative recall; keys/values/query
   uniform, keys distinct per sequence.
2. **DYCK1**: vocabulary 2 (`(`=1, `)`=0), even length L, class 0 iff the
   sequence is a balanced-parentheses (Dyck-1) word with prefixes nonnegative
   and equal counts, class 1 iff equal-count but not Dyck-1 (50/50 classes).
   Train L=8; test L=8,16,32,64,128. This is a formal-grammar/structure test.

Model: fixed-state dense recurrent `h_{t+1}=phi(h_t W^T + E[token_t])`, h0=0,
shared W, learned token embedding E (vocab×width), fixed bounded phi, and
fixed readouts `[(h[2c]-h[2c+1])/sqrt(2)]` for c classes (no learned output
head, no attention/router, no KV cache). Widths 14 and 28; params
W width² + E vocab×width.

## Frozen design

- Fresh data seed `2026124400`; model seeds `2026124401..4403`; train 2048 /
  val 512 (at train length) and test 1024 per test length for each task;
  dataset generated deterministically and hashed in pre-run manifest.
- 4000 updates, batch 64, Adam lr 0.003, clip 1.0, MSE loss to one-hot target,
  CPU single thread, validation every 500; save checkpoints/records externally.
- Per-run success: final validation accuracy >= 0.90 (argmax of readout logits).
- Per task×width: **learned** iff all 3 seeds pass validation. If learned,
  **length-generalization supported** iff median test accuracy meets all
  preregistered thresholds:
  - ASSOC_RECALL: L15 >= 0.80, L31 >= 0.70, L63 >= 0.60, L127 >= 0.50.
  - DYCK1: L32 >= 0.80, L64 >= 0.70, L128 >= 0.65.
  Otherwise that task×width is NOT_SUPPORTED; if not learned, NOT_LEARNED
  (thresholds fixed before results; no changes).
- Task verdict: `H11_LANG_<TASK>_SUPPORTED` iff at least one width meets its
  learned+thresholds criteria; `H11_LANG_<TASK>_NOT_SUPPORTED` iff any width
  learned but none meets thresholds; `H11_LANG_<TASK>_NOT_LEARNED` otherwise.
- Overall: `H11_LANGUAGE_PROTOTYPE_SUPPORTED` iff both tasks SUPPORTED;
  `H11_LANGUAGE_PROTOTYPE_PARTIAL` iff exactly one task SUPPORTED;
  `H11_LANGUAGE_PROTOTYPE_NOT_SUPPORTED` otherwise.
- Independent verifier replays all checkpoints/tests (float tolerance 1e-6
  for replay equality only), archive hashes, and recomputes verdicts/ledger.
  Failed attempts, if any, are preserved separately without editing frozen
  files.

## Limits

Tiny synthetic tasks, two widths (14/28), 3 seeds each, one data seed, CPU
only; fixed readout pairs on a few hidden coordinates; no natural language,
semantics, world knowledge, Transformer/KV-cache baseline, capacity bound,
GPU/FLOP matching, or broad H11/R14/R15/final-target claim. These prototypes
can only provide narrow evidence for/against tiny token-I/O capabilities.
Remaining 555/2000 attempts.

## Artifacts

`src/h11_language_model.py`, `src/h11lang_freeze.py`, `src/h11lang_runner.py`,
`src/h11lang_archive_manifest.py`, `src/h11lang_verify.py`,
config `configs/h11_language_v1.json`, `experiments/h11_language_v1/`,
`reports/H11_LANGUAGE_V1.md`.
