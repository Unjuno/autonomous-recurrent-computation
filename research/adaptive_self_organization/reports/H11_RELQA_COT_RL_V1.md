# H11/R14/R15 two-hop relational QA discrete intermediate-token chain-of-thought RL/hybrid v1 — result report

Date: 2026-12-17 (Asia/Tokyo). Prereg: `../preregistration/H11_RELQA_COT_RL_V1.md`; experiment: `../experiments/h11_relqa_cot_rl_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H11_RELQA_COT_RL_NOT_SUPPORTED`** (RL/hybrid arms did not meet frozen3/3 validation gate); narrow per-arm support **`H11_COT_SUP_COT_TEACHER_SUPPORTED`** (teacher-forced discrete intermediate-token chain-of-thought solved all3 seeds and all length-gen thresholds); `SUP_FINAL`, `RL_COT_PROCESS`, `HYBRID_COT_RL` all `NOT_LEARNED`. Independent verifier PASS 6/6 full training replay max diff0; new attempts12; cumulative ledger2,291.

Fresh data seed2026128400, model seeds2026128401–8403. Vocab10 (entities0–3, relations4–6, SEP7, ASK8, END9); facts `[SUBJ,REL,OBJ,SEP]` latest overwrite; query `[ASK,start,rel_a,rel_b,END]`, targets intermediate entity mid and final entity final. Train2048/val512 k4 L21; test k4/6/8 L21/29/37 each1024. CoT wrapper `TwoHopCoTTransformer` over frozen `CausalTransformerValueLM` (vocab10,out8,d16,nhead2,ff32,nlayers2,max_rel8) params4792; first4 logits at last query token predict mid, append predicted/sampled mid token, second pass last4 logits predict final. SUP_FINAL `StoryTransformerClassifier` out4 params4724 one-pass final CE. Adam lr.003,batch64,clip1,6000 updates,eval every500,gate val final≥.90 all3 seeds (and mid≥.90 for CoT), CPU single thread per run with5 parallel workers.12 runs all ok, no failures.

## Results (medians over3 seeds)

| Arm | Val final/mid pass | Val final acc | Val mid acc | Test final k4/k6/k8 | Test mid k4/k6/k8 | Params | CPU s | Verdict |
|---|---:|---:|---:|---|---|---:|---:|---|
| SUP_FINAL | 0/0 | 0.783 | — | 0.777/0.648/0.589 | — | 4,724 | 56.88 | NOT_LEARNED |
| SUP_COT_TEACHER | **3/3** | **0.984** | **0.992** | **0.984/0.957/0.898** | **0.995/0.977/0.941** | 4,792 | 103.75 | **SUPPORTED** |
| RL_COT_PROCESS | 0/0 | 0.832 | 0.727 | 0.816/0.691/0.627 | 0.715/0.600/0.519 | 4,792 | 109.23 | NOT_LEARNED |
| HYBRID_COT_RL | 2/2 | 0.980 | 0.984 | 0.976/0.948/0.878 | 0.979/0.953/0.878 | 4,792 | 98.11 | NOT_LEARNED |

- Per-seed validation final/mid: SUP_FINAL .783/.785/.777 (final only); SUP_COT_TEACHER .982/.992, .986/.990, .984/.992; RL_COT_PROCESS .832/.727, .488/.613, .863/.787; HYBRID_COT_RL .980/.984, .986/.986, .846/.723 (seed8403 failed gate). Hybrid solved2/3 seeds strongly (solved-seed final k8 .920/.878; failed seed .646); RL scratch mid k8 accuracy .519–.600.
- **Frozen criteria:** SUP_COT_TEACHER learned gate all3 seeds plus all final+mid length thresholds k6≥.75/k8≥.65 → SUPPORTED. Others learned gate false → NOT_LEARNED. Overall RL/hybrid criterion requires RL_COT_PROCESS or HYBRID_COT_RL SUPPORTED → `H11_RELQA_COT_RL_NOT_SUPPORTED`.
- **Interpretation:** discrete intermediate-token chain-of-thought with teacher-forced process supervision yields large gains on this two-hop toy over direct final-answer training (val final .984 vs .783; test k8 final .898 vs .589) and solves all3 seeds, a narrow positive for H11/R14/R15 reasoning proxy. REINFORCE over sampled intermediate token from scratch with process+final reward does not reach gate (0/3); CE→RL hybrid retains process supervision success on2/3 seeds but does not stabilize failing seed and misses3/3 gate. No natural language/open-domain semantics/scaled LLM/KV-cache efficiency/wall-clock or broad H11/R14/R15/final-target claim; broad claims remain NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h11cot_verify.py`: **PASS 6/6** (`experiments/h11_relqa_cot_rl_v1/verification.json`):11 pre-run text hashes + dataset SHA256 `fee30057c1f3cc1e8ec22778f68a60845b64b948aa68d377cf5d960c497547c7`; archive25 files/487,629 bytes full hashes(data1,records12,checkpoints12);12-run grid all ok; verifier independently replays all12 full6000-update training trajectories from seeds/minibatch RNG/torch sampling RNG in parallel workers, matching per-500 validation histories, final val/test final+mid acc/CE max diff0, checkpoint state dicts max diff0, params, summary/verdicts/ledger(12 new,prior2279,cumulative2291) recomputed.
- Code: `src/h11cot_freeze.py`, `src/h11cot_runner.py`, `src/h11cot_archive_manifest.py`, `src/h11cot_verify.py`, new `src/h11_cot_model.py`, reused frozen `src/h11_story_model.py`/`h11_assoc_model.py`/`h11_kv_transformer_model.py`; config `configs/h11_relqa_cot_rl_v1.json`; prereg `preregistration/H11_RELQA_COT_RL_V1.md`; experiment `experiments/h11_relqa_cot_rl_v1/`; external archive `~/ARC_Library/ARC_AOS_h11_relqa_cot_rl_v1`.
- Limits: synthetic10-token two-hop relational QA toy,4 entities/3 relations,k4 train/val/test k4/6/8, one minimal2-layer d16 Transformer out8 wrapper,4 arms×3 fresh seeds,6000 updates,batch64,lr.003,CPU only; two-pass CoT inference, single-sample discrete mid REINFORCE with process+final reward; no KV-cache efficiency/measured cache comparison, natural language/open-domain semantics/reasoning scalability/scaled LLM/wall-clock efficiency or broad H11/R14/R15/final-target claim.
