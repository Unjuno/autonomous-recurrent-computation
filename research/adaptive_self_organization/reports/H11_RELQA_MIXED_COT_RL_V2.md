# H11/R14/R15 two-hop relational QA mixed CE+RL chain-of-thought stabilization v2 — result report

Date: 2026-12-17 (Asia/Tokyo). Prereg: `../preregistration/H11_RELQA_MIXED_COT_RL_V2.md`; experiment: `../experiments/h11_relqa_mixed_cot_rl_v2/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H11_RELQA_MIXED_COT_RL_NOT_SUPPORTED`** (new MIXED_CE_RL failed gate 0/3); fresh-seed references `SUP_TEACHER` and old `HYBRID_SWITCH` both narrowly SUPPORTED all3 seeds; independent verifier PASS 6/6 full training replay max diff0; new attempts12; cumulative ledger2,303.

Fresh data seed2026128500, model seeds2026128501–8503. Same synthetic two-hop task as v1 with fresh data: vocab10, facts latest-overwrite, query `[ASK,start,rel_a,rel_b,END]`, targets mid/final; train2048/val512 k4 L21; test k4/6/8 L21/29/37 each1024. TwoHopCoTTransformer out8 d16/nhead2/ff32/2layers/max_rel8 params4792; Adam lr.003,batch64,clip1,6000 updates,eval500, gate val final≥.90 AND mid≥.90 all3 seeds; per-arm SUPPORTED iff gate met and median test final+mid k6≥.75,k8≥.65; CPU single thread per run with5 parallel workers.12 runs all ok.

## Results (medians over3 seeds)

| Arm | Val final/mid pass | Val final acc | Val mid acc | Test final k4/k6/k8 | Test mid k4/k6/k8 | CPU s | Verdict |
|---|---:|---:|---:|---|---|---:|---|
| SUP_TEACHER | **3/3** | **0.980** | **0.992** | **0.985/0.945/0.900** | **0.988/0.962/0.927** | 106.27 | **SUPPORTED** |
| HYBRID_SWITCH | **3/3** | 0.965 | 0.973 | 0.968/0.938/0.882 | 0.961/0.926/0.882 | 110.27 | **SUPPORTED** |
| MIXED_CE_RL | 0/0 | 0.582 | 0.652 | 0.562/0.484/0.410 | 0.651/0.496/0.441 | 108.42 | NOT_LEARNED |
| MIXED_CE_NO_RL | 0/0 | 0.551 | 0.637 | 0.571/0.461/0.409 | 0.649/0.504/0.437 | 92.39 | NOT_LEARNED |

- Per-seed validation final/mid: SUP_TEACHER .988/.992, .971/.988, .980/.994; HYBRID_SWITCH .965/.973, .953/.906, .982/.980; MIXED_CE_RL .582/.607, .549/.652, .582/.793; MIXED_CE_NO_RL .578/.621, .518/.637, .551/.773.
- **Frozen criteria:** SUP_TEACHER and HYBRID_SWITCH meet gate all3 seeds plus final+mid thresholds (HYBRID_SWITCH seed8502 k8 final .746/mid .629 but medians .882/.882 above thresholds) → SUPPORTED; MIXED_CE_RL and MIXED_CE_NO_RL fail gate → NOT_LEARNED. Overall requires MIXED_CE_RL SUPPORTED → `H11_RELQA_MIXED_COT_RL_NOT_SUPPORTED`.
- **Mechanism/interpretation:** sampling intermediate tokens from update1 and training CE on the sampled chain destabilizes learning (~.56 val final near chance) both with and without the RL reward term; teacher-forced process CE and the CE→RL switch hybrid learn strongly. The RL term did not rescue sampled-chain training; its no-RL control performed similarly poorly. Fresh-seed HYBRID_SWITCH succeeded all3 seeds whereas prior v1 seed8403 failed → strong seed/data sensitivity of the switch hybrid; teacher-forced process CoT replicates on fresh seeds. Narrow positive replication for teacher process CoT/hybrid switch only; toy only, broad H11/R14/R15/final targets remain NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h11mct_verify.py`: **PASS 6/6** (`experiments/h11_relqa_mixed_cot_rl_v2/verification.json`):11 pre-run text hashes + dataset SHA256 `45caea74253007ef294ddd5abedfc643201adc89ca1824e1c0df7fa195a1b5f2`; archive25 files/485,296 bytes full hashes(data1,records12,checkpoints12);12-run grid all ok; full6000-update training replay all12 runs in parallel workers matches validation histories, final val/test final+mid acc/CE max diff0, checkpoint state dicts max diff0, params, summary/verdicts/ledger(12 new,prior2291,cumulative2303) recomputed.
- Code: `src/h11mct_freeze.py`, `src/h11mct_runner.py`, `src/h11mct_archive_manifest.py`, `src/h11mct_verify.py`, reused frozen `src/h11_cot_model.py`/`h11_story_model.py`/`h11_assoc_model.py`/`h11_kv_transformer_model.py`; config `configs/h11_relqa_mixed_cot_rl_v2.json`; prereg `preregistration/H11_RELQA_MIXED_COT_RL_V2.md`; experiment `experiments/h11_relqa_mixed_cot_rl_v2/`; external archive `~/ARC_Library/ARC_AOS_h11_relqa_mixed_cot_rl_v2`.
- Limits: synthetic10-token two-hop relational QA toy,k4 train/val/test k4/6/8, one minimal2-layer d16 Transformer out8 wrapper,4 arms×3 fresh seeds,6000 updates,batch64,lr.003,CPU only; two-pass CoT inference, single-sample discrete mid sampling with process+final reward; no KV-cache efficiency measurement, natural language/open-domain semantics/reasoning scalability/scaled LLM/wall-clock efficiency or broad H11/R14/R15/final-target claim.
