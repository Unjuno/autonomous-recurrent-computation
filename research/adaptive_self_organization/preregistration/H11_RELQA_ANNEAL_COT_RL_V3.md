# H11/R14/R15 two-hop relational QA annealed teacher-anchored mixed CE+RL chain-of-thought v3 — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**12** (4 arms ×3 fresh seeds); prior cumulative ledger2,432 -> **2,444**
(no fixed cap).

## Scope

Prior v1 `h11_relqa_cot_rl_v1` teacher-forced CoT solved all3 seeds while
CE→RL switch hybrid solved2/3; v2 `h11_relqa_mixed_cot_rl_v2` sampled-chain
CE from update1 collapsed to chance with/without RL term, while fresh-seed
SUP_TEACHER and switch HYBRID both solved3/3. This v3 tests whether a
**gradually annealed teacher-anchored mixed branch** avoids sampled-chain
collapse and makes RL fine-tuning stable: always CE-supervise mid logits,
blend teacher-forced final CE and sampled-chain final CE with
`w_t=0.5*t/T`, and add REINFORCE on sampled mid weighted by `w_t`.
Fresh data/seeds; synthetic toy reasoning only; no natural language/open-domain
semantics/scaled-LLM/KV-cache-efficiency/wall-clock or broad H11/R14/R15/
final-target claim.

## Frozen task and model

- Fresh data seed `2026129000`; fresh model seeds `2026129001..9003`.
  Vocab10 (entities0–3, relations4–6, SEP7, ASK8, END9); facts latest
  overwrite; query `[ASK,start,rel_a,rel_b,END]`; targets intermediate entity `mid` and
  final entity `final`; train2048/val512
  k4 length21; test k4/6/8 lengths21/29/37 each1024. Dataset raw SHA256 in
  pre-run manifest.
- Frozen `TwoHopCoTTransformer` out8 d16/nhead2/ff32/nlayers2/max_rel8
  params4792; first4 last-query logits mid, append sampled/predicted token,
  second pass last4 final. Adam lr0.003,batch64,clip1.0,6,000 updates,
  eval every500, gate val final acc≥0.90 AND mid acc≥0.90 all3 seeds,
  per-arm SUPPORTED iff gate met and median test final+mid acc k6≥0.75,
  k8≥0.65; CPU single thread per run (5 parallel workers).
- Arms (4×3=12 runs):
  - `SUP_TEACHER`: CE(mid)+CE(final|true_mid).
  - `HYBRID_SWITCH`: first1,500 updates SUP_TEACHER loss, then4,500 updates
    sampled-chain final CE + REINFORCE mid reward `0.5*(mid_correct)+
    0.5*(final_correct)` rl_coef0.5 entropy0.01 baseline0.25 EMA0.9.
  - `ANNEAL_MIX_RL`: every update compute mid_logits/CE_mid, sample mid token
    from Categorical(mid_logits), compute CE_final_teacher on
    tokens+true_mid and CE_final_sampled on tokens+sampled_mid; with
    `w_t=0.5*t/6000` loss =
    `CE_mid + (1-w_t)*CE_final_teacher + w_t*CE_final_sampled
    + w_t*0.5*(-mean(logp_mid*(reward-baseline))) - 0.01*entropy`,
    reward `0.5*(sampled_mid==mid)+0.5*(sampled_final_argmax==final)`,
    baseline init0.25/ema0.9. Mid CE anchor remains always active.
  - `ANNEAL_NO_RL`: identical annealed teacher+sampled final CE +
    CE_mid without RL/entropy terms.
- CoT eval: argmax mid first pass, append predicted mid token, argmax final.
  Overall `H11_RELQA_ANNEAL_COT_RL_SUPPORTED` iff `ANNEAL_MIX_RL` SUPPORTED;
  else `_NOT_SUPPORTED`. Other arms reported descriptively; no threshold
  changes after outcomes.

## Limits

Synthetic10-token two-hop relational QA toy,4 entities/3 relations,k4
train/val/test k4/6/8, one minimal2-layer d16 Transformer out8 wrapper,
4 arms×3 fresh seeds,6000 updates,batch64,lr.003,CPU only; two-pass CoT
inference, single-sample mid sampling with process+final reward and annealed
branch weight; no KV-cache efficiency measurement, natural language/open-domain
semantics/reasoning scalability/scaled LLM/wall-clock efficiency or broad
H11/R14/R15/final-target claim.

## Artifacts

`src/h11act_freeze.py`, `src/h11act_runner.py`,
`src/h11act_archive_manifest.py`, `src/h11act_verify.py`,
reused `src/h11_cot_model.py`/`h11_story_model.py`/`h11_assoc_model.py`/
`h11_kv_transformer_model.py`, config `configs/h11_relqa_anneal_cot_rl_v3.json`,
`experiments/h11_relqa_anneal_cot_rl_v3/`,
`reports/H11_RELQA_ANNEAL_COT_RL_V3.md`.
