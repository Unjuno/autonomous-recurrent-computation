# H11/R14/R15 two-hop relational QA annealed teacher-anchored mixed CE+RL CoT v3 — result report

Date: 2026-12-17 (Asia/Tokyo). Prereg: `../preregistration/H11_RELQA_ANNEAL_COT_RL_V3.md`; experiment: `../experiments/h11_relqa_anneal_cot_rl_v3/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H11_RELQA_ANNEAL_COT_RL_SUPPORTED`** narrow; all four arms SUPPORTED3/3 gate/thresholds. Independent verifier PASS6/6 full training replay max diff0; new attempts12; cumulative ledger2,444.

Fresh data seed2026129000, model seeds2026129001–9003. Same synthetic two-hop task: vocab10, facts latest-overwrite, query `[ASK,start,rel_a,rel_b,END]`, targets mid/final; train2048/val512 k4 L21; test k4/6/8 L21/29/37 each1024. TwoHopCoTTransformer out8 d16/nhead2/ff32/2layers/max_rel8 params4792; Adam lr.003,batch64,clip1,6000 updates,eval500, gate val final≥.90 AND mid≥.90 all3; per-arm SUPPORTED iff gate met and median test final+mid k6≥.75,k8≥.65; CPU single thread/run5 workers.12 runs all ok.

## Results (medians over3 seeds)

| Arm | Val final/mid pass | Val final acc | Val mid acc | Test final k4/k6/k8 | Test mid k4/k6/k8 | CPU s | Verdict |
|---|---:|---:|---:|---|---|---:|---|
| SUP_TEACHER | **3/3** | 0.980 | 0.992 | 0.983/0.945/0.911 | 0.995/0.972/0.946 | 115.38 | SUPPORTED |
| HYBRID_SWITCH | **3/3** | 0.980 | 0.982 | 0.979/0.945/0.912 | 0.981/0.937/0.875 | 118.63 | SUPPORTED |
| ANNEAL_MIX_RL | **3/3** | 0.982 | 0.994 | 0.982/0.944/0.898 | 0.993/0.959/0.920 | 165.05 | SUPPORTED |
| ANNEAL_NO_RL | **3/3** | 0.980 | 0.994 | 0.981/0.943/0.903 | 0.994/0.964/0.938 | 163.53 | SUPPORTED |

- Per-seed validation final/mid: SUP_TEACHER .982/.992,.977/.992,.980/.992; HYBRID_SWITCH .980/.982,.973/.982,.986/.990; ANNEAL_MIX_RL .984/.992,.975/.994,.982/.994; ANNEAL_NO_RL .980/.992,.979/.994,.982/.996. All12 pass both val gates; test medians all above k6=.75,k8=.65 for final/mid.
- All four arms SUPPORTED; overall requires ANNEAL_MIX_RL SUPPORTED → **`H11_RELQA_ANNEAL_COT_RL_SUPPORTED`** narrow.
- **Vs v2 mixed failure:** sampled-chain CE from update1 collapsed (~.55–.58 val) in v2; persistent CE_mid + annealed teacher-forced final branch (`w_t=0.5*t/6000`) stabilizes learning and gates all3 seeds. But RL term did not add gain beyond supervised controls: ANNEAL_MIX_RL final test k8 .898 vs SUP_TEACHER .911 / ANNEAL_NO_RL .903; mid k8 .920 vs NO_RL .938; final CE .750 slightly better than SUP .804 but worse than NO_RL .724. HYBRID_SWITCH also solved fresh seeds3/3. Narrow hybrid stabilization positive, not evidence RL > pure supervision. Toy only; broad H11/R14/R15/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h11act_verify.py`: **PASS 6/6** (`experiments/h11_relqa_anneal_cot_rl_v3/verification.json`):11 pre-run text hashes + dataset SHA256 `87bc866a3dfdae434f2eab44146db904672987082050dc5102c297344753aa3b`; archive25 files/485,482 bytes full hashes(data1,records12,checkpoints12);12-run grid all ok; full6000-update training replay all12 runs in parallel workers matches histories/final metrics max diff0, checkpoint max diff0, params/summary/verdicts/ledger(12 new,prior2432,cumulative2444) recomputed.
- Code: `src/h11act_freeze.py`, `src/h11act_runner.py`, `src/h11act_archive_manifest.py`, `src/h11act_verify.py`, reused frozen `src/h11_cot_model.py`/`h11_story_model.py`/`h11_assoc_model.py`/`h11_kv_transformer_model.py`; config `configs/h11_relqa_anneal_cot_rl_v3.json`; prereg `preregistration/H11_RELQA_ANNEAL_COT_RL_V3.md`; experiment `experiments/h11_relqa_anneal_cot_rl_v3/`; external archive `~/ARC_Library/ARC_AOS_h11_relqa_anneal_cot_rl_v3`.
- Limits: synthetic10-token two-hop relational QA toy,4 entities/3 relations,k4 train/val/test k4/6/8, one minimal2-layer d16 Transformer out8 wrapper,4 arms×3 fresh seeds,6000 updates,batch64,lr.003,CPU only; two-pass CoT inference, single-sample mid sampling with process+final reward and annealed branch weight; no KV-cache efficiency measurement, natural language/open-domain semantics/reasoning scalability/scaled LLM/wall-clock efficiency or broad H11/R14/R15/final-target claim.
