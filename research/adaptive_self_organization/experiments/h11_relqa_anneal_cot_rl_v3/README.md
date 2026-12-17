# H11/R14/R15 two-hop relational QA annealed teacher-anchored mixed CE+RL chain-of-thought v3

Status: **COMPLETE — overall `H11_RELQA_ANNEAL_COT_RL_SUPPORTED` (narrow): all four arms SUPPORTED 3/3 validation gate and final+mid length-generalization thresholds. New `ANNEAL_MIX_RL` solved all3 seeds (val final .982/mid .994) unlike v2 sampled-chain collapse; however RL term did not outperform SUP_TEACHER or the no-RL annealed control on final test accuracy. Independent verifier PASS 6/6 full training replay max diff0.** New learning attempts **12** (4 arms ×3 fresh seeds); cumulative ledger **2,444** under user-authorized no-fixed-cap phase.

Fresh data seed `2026129000`, model seeds `2026129001–9003`. Same synthetic two-hop task as prior CoT studies with fresh data: vocab10, facts latest-overwrite, query `[ASK,start,rel_a,rel_b,END]`, targets intermediate mid and final; train2048/val512 k4 L21; test k4/6/8 L21/29/37 each1024. `TwoHopCoTTransformer` out8 d16/nhead2/ff32/2layers/max_rel8 params4792; first4 last-query logits mid, append predicted/sampled mid, second pass last4 final. Adam lr.003,batch64,clip1,6000 updates,eval500, gate val final≥.90 AND mid≥.90 all3 seeds; per-arm SUPPORTED iff gate met and median test final+mid k6≥.75,k8≥.65; CPU single thread/run5 workers. 12 runs all `ok`, no failures.

## Arms

- `SUP_TEACHER`: CE_mid+CE_final|true_mid.
- `HYBRID_SWITCH`: first1500 teacher CE, then4500 sampled-chain CE+REINFORCE mid reward0.5.
- `ANNEAL_MIX_RL`: every update CE_mid + `(1-w_t)*CE_final|true_mid + w_t*CE_final|sampled_mid` with `w_t=0.5*t/6000`, plus `w_t*0.5*REINFORCE_mid` and entropy0.01; persistent teacher anchor avoids collapse.
- `ANNEAL_NO_RL`: same annealed teacher/sampled final CE + CE_mid without RL/entropy.

## Results (medians over 3 seeds)

| Arm | Val final/mid pass | Val final acc | Val mid acc | Test final k4/k6/k8 | Test mid k4/k6/k8 | CPU s | Verdict |
|---|---:|---:|---:|---|---|---:|---|
| SUP_TEACHER | **3/3** | 0.980 | 0.992 | 0.983/0.945/0.911 | 0.995/0.972/0.946 | 115.38 | SUPPORTED |
| HYBRID_SWITCH | **3/3** | 0.980 | 0.982 | 0.979/0.945/0.912 | 0.981/0.937/0.875 | 118.63 | SUPPORTED |
| ANNEAL_MIX_RL | **3/3** | 0.982 | 0.994 | 0.982/0.944/0.898 | 0.993/0.959/0.920 | 165.05 | SUPPORTED |
| ANNEAL_NO_RL | **3/3** | 0.980 | 0.994 | 0.981/0.943/0.903 | 0.994/0.964/0.938 | 163.53 | SUPPORTED |

- **Per-seed validation final/mid:** SUP_TEACHER .982/.992, .977/.992, .980/.992; HYBRID_SWITCH .980/.982, .973/.982, .986/.990; ANNEAL_MIX_RL .984/.992, .975/.994, .982/.994; ANNEAL_NO_RL .980/.992, .979/.994, .982/.996. All12 runs pass both val gates; all test medians exceed final+mid k6≥.75/k8≥.65.
- **Frozen criteria:** all four arms SUPPORTED; overall requires `ANNEAL_MIX_RL` SUPPORTED → **`H11_RELQA_ANNEAL_COT_RL_SUPPORTED`** narrow.
- **What changed vs v2:** v2 `MIXED_CE_RL` (sampled chain from update1, no teacher final branch) collapsed to ~.55–.58 val; NOW persistent CE_mid + gradually annealed teacher-forced final branch keeps learning stable and gates all3 seeds. However **RL term did not add measured gain beyond supervised controls**: ANNEAL_MIX_RL final test k8 .898 vs SUP_TEACHER .911 and ANNEAL_NO_RL .903; mid k8 .920 vs NO_RL .938; test final CE .750 vs SUP .804 (RL slightly better than teacher) but worse than NO_RL .724. Hybrid switch also solved all3 fresh seeds. Narrow proxy stabilizing hybrid training; no claim that RL improves over pure supervision on these seeds.
- Toy only; no natural language/open-domain semantics/scaled LLM/KV-cache efficiency/wall-clock efficiency or broad H11/R14/R15/final-target claim; broad claims NOT_VERIFIED.

## Verification and limits

Independent verifier `h11act_verify.py`: **PASS 6/6**. Pre-run manifest11 text hashes+dataset SHA256 `87bc866a3dfdae434f2eab44146db904672987082050dc5102c297344753aa3b`; archive25 files / 485,482 bytes full hashes(data1,records12,checkpoints12);12-run grid all `ok`; full6000-update training replay all12 runs in parallel workers matches validation histories, final val/test final+mid acc/CE max diff0, checkpoint state dicts max diff0, params, summary/verdicts/ledger(12 new,prior2432,cumulative2444) recomputed. Limits: synthetic10-token two-hop relational QA toy,4 entities/3 relations,k4 train/val/test k4/6/8, one minimal2-layer d16 Transformer out8 wrapper,4 arms×3 fresh seeds,6000 updates,batch64,lr.003,CPU only; two-pass CoT inference, single-sample mid sampling with process+final reward and annealed branch weight; no KV-cache efficiency measurement, natural language/open-domain semantics/reasoning scalability/scaled LLM/wall-clock efficiency or broad H11/R14/R15/final-target claim.
