# H11/R14/R15 two-hop relational QA mixed CE+RL chain-of-thought stabilization v2

Status: **COMPLETE — overall `H11_RELQA_MIXED_COT_RL_NOT_SUPPORTED` because new `MIXED_CE_RL` (and sampled-chain control `MIXED_CE_NO_RL`) failed learning gate badly (.55–.58 val final), but fresh-seed references `SUP_TEACHER` and old `HYBRID_SWITCH` both SUPPORTED all3 seeds with strong length generalization. Independent verifier PASS 6/6 full training replay max diff 0.** New learning attempts **12** (4 arms ×3 fresh seeds); cumulative ledger **2,303** under user-authorized no-fixed-cap phase.

Fresh data seed `2026128500`, model seeds `2026128501..8503`. Same synthetic two-hop task as v1 but fresh seed: vocab10, facts latest-overwrite, query `[ASK,start,rel_a,rel_b,END]`, targets intermediate entity mid and final final; train2048/val512 k4 L21; test k4/6/8 L21/29/37 each1024. `TwoHopCoTTransformer` out8 d16/nhead2/ff32/2layers/max_rel8 params4792. Adam lr.003,batch64,clip1,6000 updates, eval500, gate val final acc≥.90 AND mid acc≥.90 all3 seeds; per-arm SUPPORTED iff gate met and median test final+mid acc k6≥.75,k8≥.65; CPU single thread per run (5 parallel workers). 12 runs all `ok`, no failures.

## Results (medians over 3 seeds)

| Arm | Val final/mid pass | Val final acc | Val mid acc | Test final k4/k6/k8 | Test mid k4/k6/k8 | CPU s | Verdict |
|---|---:|---:|---:|---|---|---:|---|
| SUP_TEACHER | **3/3** | **0.980** | **0.992** | **0.985/0.945/0.900** | **0.988/0.962/0.927** | 106.27 | **SUPPORTED** |
| HYBRID_SWITCH | **3/3** | 0.965 | 0.973 | 0.968/0.938/0.882 | 0.961/0.926/0.882 | 110.27 | **SUPPORTED** |
| MIXED_CE_RL | 0/0 | 0.582 | 0.652 | 0.562/0.484/0.410 | 0.651/0.496/0.441 | 108.42 | NOT_LEARNED |
| MIXED_CE_NO_RL | 0/0 | 0.551 | 0.637 | 0.571/0.461/0.409 | 0.649/0.504/0.437 | 92.39 | NOT_LEARNED |

- **Per-seed validation final/mid:** SUP_TEACHER .988/.992, .971/.988, .980/.994; HYBRID_SWITCH .965/.973, .953/.906, .982/.980; MIXED_CE_RL .582/.607, .549/.652, .582/.793; MIXED_CE_NO_RL .578/.621, .518/.637, .551/.773. All 4 arms params4792.
- **Frozen criteria:** SUP_TEACHER and HYBRID_SWITCH meet learned gate all3 seeds plus all final+mid thresholds (HYBRID_SWITCH seed8502 weaker k8 final .746/mid .629 but above thresholds; median .882/.882) → both SUPPORTED. MIXED_CE_RL and MIXED_CE_NO_RL fail gate 0/3 → NOT_LEARNED. Overall `H11_RELQA_MIXED_COT_RL_SUPPORTED` requires MIXED_CE_RL SUPPORTED → **`H11_RELQA_MIXED_COT_RL_NOT_SUPPORTED`**.
- **What happened:** sampling intermediate tokens from the model from update1 and training final CE on that sampled chain (whether or not the RL reward term is included) destabilizes learning badly (~.56 val final near chance), whereas teacher-forced process CE and the CE→RL switch hybrid learn strongly. The RL term did not rescue sampled-chain training; its control without RL performed similarly poor. Fresh-seed `HYBRID_SWITCH` solved all3 seeds whereas prior v1 seed8403 failed, showing strong seed/data sensitivity of the switch hybrid. Negative for new mixed variant; narrow positive replication for teacher-forced process CoT and CE→RL switch hybrid on fresh data/seeds. Toy only; broad H11/R14/R15/final targets NOT_VERIFIED.

## Verification and limits

Independent verifier `h11mct_verify.py`: **PASS 6/6**. Pre-run manifest11 text hashes+dataset SHA256 `45caea74253007ef294ddd5abedfc643201adc89ca1824e1c0df7fa195a1b5f2`; archive25 files / 485,296 bytes full hashes(data1,records12,checkpoints12);12-run grid all `ok`; verifier replays all12 full6000-update training trajectories in parallel workers from seeds/minibatch RNG/torch sampling RNG, matching per-500 validation histories, final val/test final+mid acc/CE max diff0, checkpoint state dicts max diff0, params, summary/verdicts/ledger(12 new,prior2291,cumulative2303) recomputed. Limits: synthetic10-token two-hop relational QA toy,k4 train/val/test k4/6/8, one minimal2-layer d16 Transformer out8 wrapper,4 arms×3 fresh seeds,6000 updates,batch64,lr.003,CPU only; two-pass CoT inference, single-sample discrete mid sampling with process+final reward; no KV-cache efficiency measurement, natural language/open-domain semantics/reasoning scalability/scaled LLM/wall-clock efficiency or broad H11/R14/R15/final-target claim.
