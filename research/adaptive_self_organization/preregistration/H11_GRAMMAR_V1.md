# H11/R14/R15 synthetic syntax agreement classification with tuned KV-cache Transformer v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered bounded pilot. Bounded new learning attempts **12** (4 models ×
3 fresh seeds); ledger 1,769 -> **1,781/2,000** (remaining 219).

## Scope

A more natural-language-like syntactic classification toy: decide whether a
synthetic English-like sentence satisfies subject-verb number agreement across
nested relative clauses. Vocabulary7: DET=0, NOUN_SG=1, NOUN_PL=2, VERB_SG=3,
VERB_PL=4, THAT=5, END=6. Sentence with k relative clauses:
`[DET, N_main, (THAT, DET, N_emb_j, V_emb_j)^k, V_main, END]` length4k+4.
Each embedded clause has internally agreeing number; main subject number is
random; class1 (valid) iff main verb agrees with main subject, class0
(invalid) iff main verb number is flipped. Train k=2 (length12); test
k=2,4,6 (lengths12,20,28). Compare fixed-state ARC binary token classifiers vs
a minimal causal Transformer LM with learned relative-position bias, tuned over
2 LRs on validation, and real incremental KV cache. Tiny synthetic grammar
agreement toy; not natural language, semantics, reasoning or a scaled LLM.

## Frozen design

- Fresh data seed `2026126100`; fresh model seeds `2026126101..6103`; train
  2048/val512 at k=2 (L12); test1024 per k in [2,4,6]; balanced class0/1
  generated deterministically by NumPy default_rng(data_seed); dataset raw
  SHA256 in pre-run manifest.
- Models (4×3=12 runs), final-position logits (after END) vs two one-hot
  classes:
  - `ARC_W14`, `ARC_W28`: `BinaryTokenRNN` fixed-state dense W, learned token
    embedding E 7×width, fixed 2-class readout pairs; params width²+7×width
    (294/980); 5000 updates, batch64, Adam lr0.003, clip1.0, CPU single thread.
  - `TFKV_D16_LR0010`, `TFKV_D16_LR0030`: `CausalTransformerValueLM`
    (vocab7, out_classes2, d_model16, nhead2, ff32, nlayers2, relative bias
    max_rel8, no absolute positional encoding; params recorded exactly; real
    incremental KV cache), 5000 updates, batch64, Adam lr {0.001,0.003},
    clip1.0, CPU single thread.
- Validation every500; gate val accuracy>=0.90. Checkpoints/records external
  with archive manifest; independent verifier replays all 12 checkpoints,
  accuracy/MSE at all k, params, KV-cache tensor bytes via real cached forward
  at each test length (batch1; cached-vs-full logits max diff<=1e-5), fixed
  ARC state bytes width×4, selection/verdicts/ledger.
- **Validation-only LR selection:** highest final validation pass count (n/3),
  then higher median final validation accuracy, then fixed order LR0010,
  LR0030. Test never used for selection.
- **Verdicts (fixed):** per model learned iff all3 seeds val acc>=0.90;
  SUPPORTED iff learned and median test accuracy meets all thresholds
  k4/L20>=0.80 AND k6/L28>=0.75; else NOT_SUPPORTED/NOT_LEARNED. Overall
  `H11_GRAMMAR_KV_COMPARISON_SUPPORTED` iff selected Transformer SUPPORTED and
  at least one ARC width SUPPORTED; else
  `H11_GRAMMAR_KV_COMPARISON_NOT_SUPPORTED`. Report all metrics/bytes/CPU; no
  threshold changes after outcomes.

## Limits

Synthetic7-token grammar agreement classification, train L12/test L12/20/28,
two small ARC widths, one minimal 2-layer relative-bias Transformer size with
2 LR candidates, 3 fresh seeds, CPU only; measured tensor bytes
implementation-specific, no wall-clock efficiency/natural language/semantics/
reasoning/scaled Transformer or broad H11/R14/R15/final-target claim.
Remaining219/2000 attempts.

## Artifacts

`src/h11_grammar_model.py`, `src/h11gr_freeze.py`, `src/h11gr_runner.py`,
`src/h11gr_archive_manifest.py`, `src/h11gr_verify.py`,
config `configs/h11_grammar_v1.json`, `experiments/h11_grammar_v1/`,
`reports/H11_GRAMMAR_V1.md`.
