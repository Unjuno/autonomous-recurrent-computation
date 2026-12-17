# H11/R14/R15 synthetic two-hop relational composition QA with tuned KV-cache Transformer v1 — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**12** (4 models ×3 fresh seeds); prior cumulative ledger2,150 -> **2,162**
(no fixed cap).

## Scope and novelty

Prior H11 story-QA task asked latest-location retrieval over overwriting facts.
This v1 uses a different **two-hop relational composition** reasoning task:
facts state relations between4 entities/3 relations; a two-relation question
asks for the entity reached after composing two latest-fact transitions. Tests
whether fixed-state ARC widths28/56 and a KV-cache Transformer can learn
two-hop composition and extrapolate from train k=4 to longer stories k=6/8.
Synthetic language-reasoning toy only; not natural language, open-domain
semantics or scaled LLM.

## Frozen task and model

- Fresh data seed `2026127600`; fresh model seeds `2026127601..7603`.
  Deterministic NumPy generation. Vocabulary10: entities E0–E3=0..3, relations
  R0–R2=4..6, SEP=7, ASK=8, END=9.
- Story with k facts `[SUBJ,REL,OBJ,SEP]`, each subject entity0..3, relation
  token0..2 (stored as4+r), object entity0..3; later facts overwrite earlier
  transitions for the same (subject,relation). Question
  `[ASK, start_entity, rel_a, rel_b, END]`; semantics follow latest transition
  start --rel_a--> mid then mid --rel_b--> target. (start,rel_a,rel_b) is
  sampled uniformly among valid two-hop queries in the generated story; if
  none exists story regenerated. Target is4-way target entity. Story length
  `4k+5`. Train k=4 (L21,2048), validation k=4 (L21,512), test k=4/6/8
  (L21/29/37,1024 each). Dataset raw SHA256 in pre-run manifest.
- Models (4×3=12 runs), cross-entropy training, final logits4 classes,8000
  updates,batch64,Adam lr0.003 for ARC / {0.001,0.003} for Transformer,
  clip1.0, CPU single thread, eval every500:
  - `ARC_W28`, `ARC_W56`: `StoryRNN` fixed-state dense W, learned token
    embedding10×width, fixed pair-difference readout
    `(h0−h1,h2−h3,h4−h5,h6−h7)/sqrt2`; params width²+10×width (1064/3696);
    state bytes width×4 (112/224).
  - `TFKV_D16_LR0010`, `TFKV_D16_LR0030`: `StoryTransformerClassifier`
    wrapping `CausalTransformerValueLM` (vocab10,out_classes4,d_model16,
    nhead2,ff32,nlayers2,relative-position bias max_rel8, real incremental KV
    cache), params recorded, LR validation-selected.
- Validation gate final accuracy>=0.90 all3 seeds for `LEARNED`. Per-model
  `SUPPORTED` iff learned and median test accuracy k6/L29>=0.75 AND
  k8/L37>=0.65; else NOT_SUPPORTED/NOT_LEARNED.
- **Validation-only Transformer LR selection:** among LR0010/LR0030 choose
  highest final validation pass count(n/3), then lower median final validation
  CE, then fixed order LR0010,LR0030. Test never used.
- Overall `H11_RELQA_KV_COMPARISON_SUPPORTED` iff selected Transformer
  SUPPORTED and at least one ARC width SUPPORTED; else
  `H11_RELQA_KV_COMPARISON_NOT_SUPPORTED`. Report all metrics/state/KV bytes/
  CPU; no thresholds changed after outcomes.

## Limits

Synthetic10-token two-hop relational composition QA toy,4 entities/3
relations/trainL21/testL21/29/37, ARC widths28/56 vs one minimal2-layer
relative-bias Transformer size with2 LR candidates,3 fresh seeds,8000 updates,
CPU only; measured tensor bytes implementation-specific, no wall-clock
efficiency, natural language, open-domain semantics/reasoning, scaled
Transformer or broad H11/R14/R15/final-target claim.

## Artifacts

`src/h11rel_freeze.py`, `src/h11rel_runner.py`,
`src/h11rel_archive_manifest.py`, `src/h11rel_verify.py`,
config `configs/h11_twohop_relqa_v1.json`,
`experiments/h11_twohop_relqa_v1/`,
`reports/H11_TWO_HOP_RELQA_V1.md`.
