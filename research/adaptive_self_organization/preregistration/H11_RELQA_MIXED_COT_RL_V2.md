# H11/R14/R15 two-hop relational QA mixed CE+RL chain-of-thought stabilization v2 — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**12** (4 arms ×3 fresh seeds); prior cumulative ledger2,291 -> **2,303**
(no fixed cap).

## Scope

Prior `h11_relqa_cot_rl_v1` (fresh seed2026128400/seeds8401–8403) showed
teacher-forced discrete intermediate-token CoT (`SUP_COT_TEACHER`) solved all
3 seeds and length generalization, while CE→RL switch hybrid solved2/3 seeds
but failed seed8403 and from-scratch RL failed gate. This v2 addresses that
**hybrid seed-instability** on fresh data/seeds by keeping a supervised
intermediate-CE anchor throughout training: new `MIXED_CE_RL` samples a
discrete intermediate token every update, trains CE on mid logits and final
logits conditioned on the sampled token, plus a REINFORCE reward term for the
intermediate choice; `MIXED_CE_NO_RL` is the identical sampled-chain control
without RL gradient; old `HYBRID_SWITCH` and `SUP_TEACHER` are fresh-seed
references. Synthetic toy reasoning only; no natural-language/open-domain/
scaled-LLM/KV-cache-efficiency or broad H11/R14/R15/final-target claim.

## Frozen task and model

- Fresh data seed `2026128500`; fresh model seeds `2026128501..8503`.
  Vocab10 (entities0–3, relations4–6, SEP7, ASK8, END9); facts
  `[SUBJ,REL,OBJ,SEP]` latest-fact overwrite; two-hop query
  `[ASK,start,rel_a,rel_b,END]`, targets intermediate entity `mid` and final
  entity `final`. Train2048/validation512 k4 length21; test k4/6/8 lengths
  21/29/37 each1024. Dataset raw SHA256 in pre-run manifest.
- Model frozen `TwoHopCoTTransformer` (`src/h11_cot_model.py`, wrapping
  `CausalTransformerValueLM(vocab10,out_classes8,d16,nhead2,ff32,nlayers2,
  max_rel8)`, params4792). First4 last-query logits = mid head; append
  predicted/sampled mid token; second pass last4 logits = final head. Adam
  lr0.003,batch64,clip1.0,6,000 updates, eval every500 on validation, CPU
  single thread per run (5 parallel workers; per-run CPU timing).
- Arms (4×3=12 runs):
  - `SUP_TEACHER`: teacher-forced process training (append true mid token to
    tokens; CE(mid)+CE(final) on two passes).
  - `HYBRID_SWITCH`: first1,500 updates `SUP_TEACHER` loss, then4,500 updates
    `RL_COT_PROCESS` loss (sample mid token, final CE on sampled chain +
    REINFORCE on mid with reward `0.5*(mid_correct)+0.5*(final_correct)`).
  - `MIXED_CE_RL`: all6,000 updates sample mid token from Categorical(mid
    logits), append sampled token, compute `loss = CE_mid + CE_final(sampled)
    + 0.5*(-mean(logp_mid*(reward-baseline))) - 0.01*entropy`, reward
    `0.5*(sampled_mid==mid)+0.5*(final_argmax==final)`, EMA baseline init0.25
    ema0.9.
  - `MIXED_CE_NO_RL`: identical to `MIXED_CE_RL` except RL/entropy terms
    omitted (`loss=CE_mid+CE_final(sampled)`), controlling whether the RL
    term contributes beyond CE on sampled chains.
- CoT evaluation: argmax mid from first pass, append predicted token, argmax
  final from second pass. Gate: final val acc≥0.90 all3 seeds AND mid val
  acc≥0.90 all3 seeds. Per-arm `SUPPORTED` iff learned gate met AND median
  test final acc k6≥0.75,k8≥0.65 AND median test mid acc k6≥0.75,k8≥0.65;
  else `NOT_SUPPORTED` if learned else `NOT_LEARNED`. Overall
  `H11_RELQA_MIXED_COT_RL_SUPPORTED` iff `MIXED_CE_RL` is SUPPORTED;
  else `_NOT_SUPPORTED`. Other arms reported descriptively; no post-hoc
  threshold changes.

## Limits

Synthetic10-token two-hop relational QA toy,4 entities/3 relations,k4
train/val/test k4/6/8, one minimal2-layer Transformer d16/out8 wrapper,
4 arms×3 fresh seeds,6,000 updates,batch64,lr0.003,CPU only; two-pass CoT
inference, single-sample discrete mid sampling with process+final reward;
no KV-cache efficiency measurement, natural language/open-domain semantics/
reasoning scalability/scaled LLM/wall-clock efficiency or broad
H11/R14/R15/final-target claim.

## Artifacts

`src/h11mct_freeze.py`, `src/h11mct_runner.py`,
`src/h11mct_archive_manifest.py`, `src/h11mct_verify.py`,
reused `src/h11_cot_model.py`/`h11_story_model.py`/`h11_assoc_model.py`/
`h11_kv_transformer_model.py`, config `configs/h11_relqa_mixed_cot_rl_v2.json`,
`experiments/h11_relqa_mixed_cot_rl_v2/`,
`reports/H11_RELQA_MIXED_COT_RL_V2.md`.
