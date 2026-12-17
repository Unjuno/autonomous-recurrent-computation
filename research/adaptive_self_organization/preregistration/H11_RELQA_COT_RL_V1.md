# H11/R14/R15 two-hop relational QA with discrete intermediate-token chain-of-thought and RL/hybrid training v1 — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**12** (4 arms ×3 fresh seeds); prior cumulative ledger2,279 -> **2,291**
(no fixed cap).

## Scope

Prior two-hop relational QA v1/v2 (`h11_twohop_relqa_v1`,
`h11_twohop_relqa_curriculum_v2`) trained a single final-answer classifier;
direct/one-hop curriculum Transformer remained below validation gate (.80),
while direct policy-gradient story-QA was negative. This v1 introduces a new
**discrete intermediate-token chain-of-thought** method: from facts and query
`[ASK,start,rel_a,rel_b,END]`, a minimal 2-layer Transformer first predicts
an intermediate entity token (result of first hop), appends that predicted
token to the sequence, then predicts the final entity from the augmented
sequence. Fresh data/seeds; 4 arms compare final-answer baseline, teacher-forced
supervised process training, REINFORCE over discrete intermediate selection
with process+final reward, and CE→RL hybrid. Synthetic toy reasoning only; no
natural language/open-domain semantics/scaled LLM or broad H11/R14/R15/
final-target claim.

## Frozen task and model

- Fresh data seed `2026128400`; fresh model seeds `2026128401..8403`.
  Vocab10 (entities E0–E3=0..3, relations R0–R2=4..6, SEP7, ASK8, END9).
  Facts `[SUBJ,REL,OBJ,SEP]` with latest-fact overwrite for same (subject,
  relation). Two-hop examples: k=4 facts, query `[ASK,start,rel_a,rel_b,END]`
  sampled among valid two-hop compositions; targets are intermediate entity
  `mid=trans[(start,rel_a)]` and final entity `final=trans[(mid,rel_b)]`.
  Train2048, validation512, at k4 length21; test k4/6/8 lengths21/29/37 each
  1024. Dataset raw SHA256 in pre-run manifest.
- Model `TwoHopCoTTransformer`: frozen `CausalTransformerValueLM(vocab10,
  out_classes8,d_model16,nhead2,ff32,nlayers2,max_rel8)` wrapper; params4792,
  real causal relative-bias Transformer; `forward_last(tokens)` returns
  length8 logits at last position: first4 = intermediate-entity head, last4 =
  final-entity head. Baseline `SUP_FINAL` uses
  `StoryTransformerClassifier(vocab10,out_classes4,d16,nhead2,ff32,nlayers2,
  max_rel8)` params4724 (one-pass final answer only). Adam lr0.003,batch64,
  clip1.0, 6,000 updates, eval every500 on validation, CPU single thread per run
  (independent runs may execute in parallel with per-run CPU timing).
- **CoT inference:** first pass over query tokens gives mid logits (first4);
  take argmax mid token, append it to tokens, second pass gives final logits
  (last4); predict argmax final. `SUP_FINAL` predicts final logits (4) directly
  from one pass.
- Arms (4×3=12 runs):
  - `SUP_FINAL`: CE(final logits, y_final) only.
  - `SUP_COT_TEACHER`: teacher-forced two-pass supervised process training:
    mid logits from tokens compared to y_mid (CE) plus final logits from
    tokens+true_mid compared to y_final (CE); loss=CE_mid+CE_final.
  - `RL_COT_PROCESS`: from scratch, no CE on mid head: first pass samples discrete
    mid token from Categorical(mid logits), append sampled token, supervised
    final CE on second-pass final logits, plus REINFORCE mid-head policy
    gradient with reward `0.5*(sampled_mid==y_mid)+0.5*(final_argmax==y_final)`,
    EMA baseline initialized0.25 (ema0.9), entropy_coef0.01, rl_coef0.5:
    `loss=CE_final + 0.5*(-(logp_mid*(reward-baseline)).mean())
    - 0.01*entropy`.
  - `HYBRID_COT_RL`: first1,500 updates `SUP_COT_TEACHER` loss, remaining4,500
    updates `RL_COT_PROCESS` loss with same baseline/reward settings.
- Record final validation/test final acc/CE and intermediate acc/CE (None for
  SUP_FINAL where unavailable), per-update-500 validation history, checkpoint,
  params and CPU. Gate: final val acc≥0.90 on all3 seeds; for CoT arms also
  mid val acc≥0.90 on all3 seeds. Per-arm `SUPPORTED` iff learned gate met
  AND median test final acc k6≥0.75 and k8≥0.65 AND (for CoT arms) median test
  mid acc k6≥0.75 and k8≥0.65; else `NOT_SUPPORTED` if learned gate met else
  `NOT_LEARNED`. Overall `H11_RELQA_COT_RL_SUPPORTED` iff at least one of
  `RL_COT_PROCESS` or `HYBRID_COT_RL` is SUPPORTED; else `_NOT_SUPPORTED`.
  `SUP_COT_TEACHER` and `SUP_FINAL` verdicts reported descriptively.

## Limits

Synthetic10-token two-hop relational QA toy,4 entities/3 relations, k4 facts
train/val/test and test k6/k8, one minimal2-layer Transformer d16/out8 wrapper,
4 arms×3 fresh seeds,6,000 updates, batch64,lr0.003, CPU only; two-pass CoT
inference and single-sample mid-token REINFORCE with process+final reward;
no KV-cache efficiency measurement, natural language/open-domain semantics,
reasoning scalability, wall-clock efficiency or broad H11/R14/R15/final-target
claim.

## Artifacts

`src/h11cot_freeze.py`, `src/h11cot_runner.py`,
`src/h11cot_archive_manifest.py`, `src/h11cot_verify.py`,
`src/h11_cot_model.py`, config `configs/h11_relqa_cot_rl_v1.json`,
`experiments/h11_relqa_cot_rl_v1/`,
`reports/H11_RELQA_COT_RL_V1.md`.
