# H11/R14/R15 synthetic two-hop relational QA with one-hop→two-hop hybrid curriculum v2 — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**12** (4 models ×3 fresh seeds); prior cumulative ledger2,216 -> **2,228**
(no fixed cap).

## Scope

Prior `h11_twohop_relqa_v1` trained directly on two-hop questions; all4
models failed val≥0.90 gate, though Transformer partially learned (~.80 val,
.65 k6, .59–.62 k8) while ARC stayed near chance. This v2 tests an improved
**hybrid training curriculum**: first2,000 updates on one-hop relation lookup
`[ASK,start,rel,END]`, then8,000 updates on two-hop composition
`[ASK,start,rel_a,rel_b,END]`, total10,000 updates, with fresh data/model
seeds. Compares fixed-state ARC widths28/56 and KV-cache Transformer d16 with
2 validation-selected LRs. Synthetic reasoning toy only; not natural language,
open-domain semantics or scaled LLM.

## Frozen task and model

- Fresh data seed `2026127900`; fresh model seeds `2026127901..7903`.
  Vocab10 (entities E0–E3=0..3, relations R0–R2=4..6, SEP7, ASK8, END9).
  Facts `[SUBJ,REL,OBJ,SEP]` with latest-fact overwrite for same(subject,rel).
  - One-hop train: k=4 facts, question `[ASK,start,rel,END]` for a valid
    latest transition, target entity; 2048 rows; stage1 2,000 updates.
  - Two-hop train/validation k=4 (L21), test k=4/6/8 (L21/29/37): question
    `[ASK,start,rel_a,rel_b,END]` sampled among valid two-hop compositions;
    train2048,val512,test1024 each k. Stage2 8,000 updates on two-hop train.
  - Dataset raw SHA256 in pre-run manifest; all target counts recorded.
- Models (4×3=12 runs): `ARC_W28`, `ARC_W56` (`StoryRNN` fixed-state denseW,
  learned vocab embedding10×width, fixed pair-difference readout, params
  1064/3696,state bytes112/224,lr0.003) and `TFKV_D16_LR0010`,
  `TFKV_D16_LR0030` (`StoryTransformerClassifier` wrapping
  `CausalTransformerValueLM`, vocab10,out4,d16,nhead2,ff32,nlayers2,max_rel8,
  real incremental KV cache, params4724, LR validation-selected).
- Cross-entropy training,batch64,clip1.0,CPU single thread, eval every500
  during stage2; validation gate≥0.90 all3 seeds for `LEARNED`; per-model
  `SUPPORTED` iff learned and median test accuracy k6/L29≥0.75 AND k8/L37≥0.65.
  Validation-only Transformer LR selection: highest val pass count, lower
  median val CE, fixed order LR0010/LR0030. Overall
  `H11_RELQA_CURRICULUM_KV_COMPARISON_SUPPORTED` iff selected TF SUPPORTED and
  at least one ARC width SUPPORTED; else NOT_SUPPORTED. No threshold changes.

## Limits

Synthetic10-token one/two-hop relational QA toy,4 entities/3 relations,
one-hop2000+two-hop8000 updates, trainL21/testL21/29/37, ARC widths28/56 vs
one minimal2-layer relative-bias Transformer d16 with2 LRs,3 fresh seeds,CPU
only; implementation-specific tensor bytes, no wall-clock efficiency/natural
language/open-domain semantics/reasoning/scaled Transformer or broad
H11/R14/R15/final-target claim.

## Artifacts

`src/h11rc_freeze.py`, `src/h11rc_runner.py`,
`src/h11rc_archive_manifest.py`, `src/h11rc_verify.py`,
config `configs/h11_twohop_relqa_curriculum_v2.json`,
`experiments/h11_twohop_relqa_curriculum_v2/`,
`reports/H11_TWO_HOP_RELQA_CURRICULUM_V2.md`.
