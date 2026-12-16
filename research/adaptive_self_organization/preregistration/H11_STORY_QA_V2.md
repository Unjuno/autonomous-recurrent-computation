# H11/R14/R15 synthetic story-QA latest-location reasoning with cross-entropy objective v2 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered bounded intervention following the frozen v1 negative learning
gate (one-hot MSE training was seed-unstable). Bounded new learning attempts
**18** (6 models × 3 fresh seeds); ledger 1,871 -> **1,889/2,000** (remaining
111).

## Scope and change from v1

Same bAbI-like synthetic story-QA benchmark and model families as frozen v1,
but a new independent dataset and fresh model seeds, and **training loss
changed to cross-entropy over 4 class logits instead of MSE against one-hot
targets**. Evaluation records accuracy and cross-entropy loss (plus model
params and KV-cache bytes). Hypothesis: cross-entropy stabilizes training and
enables reproducible learning/length generalization where v1 failed the 3/3
validation gate. Still a synthetic 13-token latest-location toy, not natural
language, open-domain semantics/reasoning or a scaled LLM.

## Frozen design

- Fresh data seed `2026126400`; fresh model seeds `2026126401..6403`;
  deterministic NumPy default_rng(data_seed) generation. Vocab13:
  P0-P3=0..3, L0-L3=4..7, WENT=8, SEP=9, ASK=10, WHERE=11, END=12.
  Stories: k facts `[PERSON,WENT,PLACE,SEP]` (latest visit overwrites earlier),
  question `[ASK,PERSON_q,WHERE,END]` asking latest place of a person appearing
  in the story; target 4-way place class. Train k=4 (L20, 2048 rows),
  validation k=4 (L20, 512), test k=4/6/8 (L20/28/36, 1024 rows each). Raw
  dataset SHA256 in pre-run manifest.
- Models (6×3=18 runs), 4-class final logits, training objective cross-entropy:
  - `ARC_W14`, `ARC_W28`, `ARC_W56`: `StoryRNN` fixed-state dense W, learned
    token embedding 13×width, fixed pair-difference readout
    `(h0−h1,h2−h3,h4−h5,h6−h7)/sqrt2`; params width²+13×width =
    378/1148/3864; 5000 updates, batch64, Adam lr0.003, clip1.0, CPU single
    thread; fixed state bytes width×4 (56/112/224).
  - `TFKV_D16_LR0003`, `TFKV_D16_LR0010`, `TFKV_D16_LR0030`:
    `StoryTransformerClassifier` wrapping `CausalTransformerValueLM` (vocab13,
    out_classes4, d_model16, nhead2, ff32, nlayers2, relative-position bias
    max_rel8, no absolute positional encoding; real incremental KV cache),
    5000 updates, batch64, Adam lr {0.0003,0.001,0.003}, clip1.0, CPU single
    thread.
- Evaluation every500; validation gate final accuracy>=0.90 on all3 seeds for
  "learned". Checkpoints/records external with archive manifest; independent
  verifier replays all18 checkpoints, accuracy/cross-entropy at all k, params,
  KV-cache tensor bytes via real cached forward at each test length (batch1;
  cached-vs-full logits max diff<=1e-5), fixed ARC state bytes width×4,
  selection/verdicts/ledger.
- **Validation-only LR selection:** among Transformer LR candidates choose
  highest final validation pass count (n/3), then lower median final validation
  cross-entropy, then fixed order LR0003, LR0010, LR0030. Test never used for
  selection.
- **Verdicts (fixed):** per model learned iff all3 seeds final validation
  accuracy>=0.90; SUPPORTED iff learned and median test accuracy meets both
  thresholds k6/L28>=0.75 AND k8/L36>=0.70; else NOT_SUPPORTED/NOT_LEARNED.
  Overall `H11_STORY_QA_CE_KV_COMPARISON_SUPPORTED` iff selected Transformer
  SUPPORTED and at least one ARC width SUPPORTED; else
  `H11_STORY_QA_CE_KV_COMPARISON_NOT_SUPPORTED`. Report all metrics/bytes/CPU;
  no threshold changes after outcomes.

## Limits

Synthetic 13-token latest-location story-QA toy, train L20/test L20/28/36, ARC
widths14/28/56, one minimal2-layer relative-bias Transformer size with 3 LR
candidates selected on validation, 3 fresh seeds, cross-entropy training, CPU
only; measured tensor bytes implementation-specific, no wall-clock efficiency,
natural language, open-domain semantics/reasoning, scaled Transformer or broad
H11/R14/R15/final-target claim. Remaining111/2000 attempts.

## Artifacts

`src/h11_story_model.py`, `src/h11sq2_freeze.py`, `src/h11sq2_runner.py`,
`src/h11sq2_archive_manifest.py`, `src/h11sq2_verify.py`, config
`configs/h11_story_qa_v2.json`, `experiments/h11_story_qa_v2/`,
`reports/H11_STORY_QA_V2.md`.
