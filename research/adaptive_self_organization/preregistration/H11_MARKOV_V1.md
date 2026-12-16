# H11/R14/R15 order-2 Markov next-token prediction prototype v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered tiny token-I/O/language-model-like prototype. Bounded new
learning attempts **6** (2 widths × 3 fresh seeds); ledger 1,499 -> **1,505/2,000**
(remaining 495).

## Scope

A stronger fixed-state token-I/O test than prior last-token/class tasks:
next-token prediction on a deterministic 4-token order-2 Markov language
(`next = T[prev2, prev1]`) with train length 8 and test lengths 8/16/32/64/128.
The model has no KV cache/attention; fixed dense state W, learned token
embedding E, fixed bounded phi, fixed 4-class readout pairs, no learned output
head. Tiny synthetic language-like token task; not natural language, semantics,
world knowledge, grammar theory, or a KV-cache baseline comparison.

## Frozen design

- Fresh data seed `2026124900`; fresh model seeds `2026124901..4903`; widths
  14 and 28. Vocabulary {0,1,2,3}; fixed deterministic table
  `T = [[2,0,3,1],[3,2,0,1],[1,3,2,0],[0,1,3,2]]` (each row permutation).
  Sequences: first two tokens uniform i.i.d.; for i>=2,
  `token_i = T[token_{i-2}, token_{i-1}]`.
- Dataset rows: train 2048 at L=8, validation 512 at L=8, test 1024 per length
  L in [8,16,32,64,128]; dataset raw SHA256 in pre-run manifest. Model input
  tokens shape (B,L); after consuming token t, 4 fixed readouts
  `(h[2c]-h[2c+1])/sqrt(2)` produce logits for token t+1, evaluated for
  t=1..L-2 (order-2 context; excludes t=0 random first pair transition).
  MSE loss between logits and one-hot target token, mean over t=1..L-2.
- Width 14 params W196+E56=252; width 28 params W784+E112=896; 5000 updates,
  batch64, Adam lr0.003, clip1.0, CPU single thread, validation every 500.
  Checkpoints/records saved externally; archive manifest hashes all files.
- **Verdicts (fixed):** per width, learned iff all 3 seeds final validation
  accuracy >=0.90. If learned, length-generalization supported iff median test
  accuracy meets all thresholds: L16 >=0.90, L32 >=0.85, L64 >=0.80,
  L128 >=0.75; otherwise NOT_SUPPORTED; if not learned, NOT_LEARNED (width
  verdict). Overall `H11_MARKOV_LENGTH_GENERALIZATION_SUPPORTED` iff at least
  one width learned and meets all thresholds; `H11_MARKOV_LENGTH_GENERALIZATION_NOT_SUPPORTED`
  iff any width learned but none meets all thresholds; else
  `H11_MARKOV_NOT_LEARNED`. Report both widths, params, CPU and all metrics;
  no threshold changes after outcomes.

## Limits

Deterministic toy 4-token finite-state transition table, two widths, 3 fresh
seeds, one data seed, fixed readout pairs, CPU only; no natural language,
semantics, reasoning, Transformer/KV-cache empirical baseline, capacity bound,
GPU/FLOP matching, or broad H11/R14/R15/final-target claim. Constant memory
structure (fixed state width independent of L) is not measured resource
reduction here; H13 memory accounting remains arithmetic-only.

## Artifacts

`src/h11_markov_model.py`, `src/h11m_freeze.py`, `src/h11m_runner.py`,
`src/h11m_archive_manifest.py`, `src/h11m_verify.py`,
config `configs/h11_markov_v1.json`, `experiments/h11_markov_v1/`,
`reports/H11_MARKOV_V1.md`.
