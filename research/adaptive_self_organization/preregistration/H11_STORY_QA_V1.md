# H11/R14/R15 synthetic story-QA latest-location reasoning with tuned KV-cache Transformer v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered bounded pilot. Bounded new learning attempts **18** (6 models ×
3 fresh seeds); ledger 1,853 -> **1,871/2,000** (remaining 129).

## Scope

A bAbI-like synthetic language-reasoning toy: a short story lists k statements
`[PERSON, WENT, PLACE, SEP]` with four possible persons (tokens 0–3) and four
possible places (tokens 4–7); persons may visit multiple places and the latest
visit overwrites earlier ones. Then a question `[ASK, PERSON_q, WHERE, END]`
asks for the latest place of person q, where q is chosen uniformly among persons
appearing in the story. Target is the 4-way place class (place token − 4).
Story length is `4k+4`. Train k=4 (L20, 2048 rows), validation k=4 (L20, 512),
test k=4,6,8 (L20/28/36, 1024 rows each). This tests multi-entity latest-fact
tracking and question-conditioned retrieval, not natural language,
general semantics, open-domain reasoning or scaled LLM capability.

## Frozen design

- Fresh data seed `2026126300`; fresh model seeds `2026126301..6303`;
  deterministic NumPy default_rng(data_seed) generation; raw dataset SHA256 in
  pre-run manifest. Vocab13: P0-P3=0..3, L0-L3=4..7, WENT=8, SEP=9, ASK=10,
  WHERE=11, END=12.
- Models (6×3=18 runs), 4-class final logits vs one-hot target:
  - `ARC_W14`, `ARC_W28`, `ARC_W56`: `StoryRNN` fixed-state dense W, learned
    token embedding E 13×width, fixed pair-difference readout
    `(h0−h1,h2−h3,h4−h5,h6−h7)/sqrt2` (no learned readout); params
    width²+13×width = 378/1148/3864; 5000 updates, batch64, Adam lr0.003,
    clip1.0, CPU single thread; fixed state bytes width×4 (56/112/224).
  - `TFKV_D16_LR0003`, `TFKV_D16_LR0010`, `TFKV_D16_LR0030`:
    `StoryTransformerClassifier` wrapping `CausalTransformerValueLM` (vocab13,
    out_classes4, d_model16, nhead2, ff32, nlayers2, relative-position bias
    max_rel8, no absolute positional encoding; params recorded exactly; real
    incremental KV cache), 5000 updates, batch64, Adam lr {0.0003,0.001,0.003},
    clip1.0, CPU single thread.
- Validation every500; gate final validation accuracy>=0.90 all3 seeds for
  "learned". Checkpoints/records external with archive manifest; independent
  verifier replays all18 checkpoints, accuracy/MSE at all k, params, KV-cache
  tensor bytes via real cached forward at each test length (batch1; cached-vs-
  full logits max diff<=1e-5), fixed ARC state bytes width×4,
  selection/verdicts/ledger.
- **Validation-only LR selection:** among Transformer LR candidates choose
  highest final validation pass count (n/3), then lower median final validation
  MSE (one-hot MSE), then fixed order LR0003, LR0010, LR0030. Test never used
  for selection.
- **Verdicts (fixed):** per model learned iff all3 seeds final validation
  accuracy>=0.90; SUPPORTED iff learned and median test accuracy meets both
  thresholds k6/L28>=0.75 AND k8/L36>=0.70; else NOT_SUPPORTED/NOT_LEARNED.
  Overall `H11_STORY_QA_KV_COMPARISON_SUPPORTED` iff selected Transformer
  SUPPORTED and at least one ARC width SUPPORTED; else
  `H11_STORY_QA_KV_COMPARISON_NOT_SUPPORTED`. Report all metrics/bytes/CPU; no
  threshold changes after outcomes.

## Limits

Synthetic 13-token story-QA task with 4 persons/places and latest-location
retrieval, train L20/test L20/28/36, ARC widths14/28/56, one minimal2-layer
relative-bias Transformer size with 3 LR candidates selected on validation, 3
fresh seeds, CPU only; measured tensor bytes implementation-specific, no
wall-clock efficiency, natural-language, open-domain semantics/reasoning,
scaled Transformer or broad H11/R14/R15/final-target claim.
Remaining129/2000 attempts.

## Artifacts

`src/h11_story_model.py`, `src/h11st_freeze.py`,
`src/h11st_runner.py`, `src/h11st_archive_manifest.py`,
`src/h11st_verify.py`, config `configs/h11_story_qa_v1.json`,
`experiments/h11_story_qa_v1/`, `reports/H11_STORY_QA_V1.md`.
