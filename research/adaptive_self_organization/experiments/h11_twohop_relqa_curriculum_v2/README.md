# H11/R14/R15 two-hop relational QA with one-hop→two-hop hybrid curriculum v2

Status: **COMPLETE — `H11_RELQA_CURRICULUM_KV_COMPARISON_NOT_SUPPORTED`; all four models `NOT_LEARNED` under frozen3/3 validation accuracy≥0.90 gate; curriculum did not exceed direct-training Transformer accuracy and ARC remained near chance; independent verifier PASS 6/6.** New learning attempts **12**; cumulative ledger **2,228** under user-authorized no-fixed-cap phase.

Fresh data seed2026127900, model seeds2026127901–7903. Vocab10 (entities0–3, relations4–6, SEP7, ASK8, END9). Stage1 one-hop pretraining:2048 stories k=4, question `[ASK,start,rel,END]`, target entity,2000 updates. Stage2 two-hop curriculum: two-hop train/val k4 L21 (2048/512), test k4/6/8 L21/29/37/1024,8000 updates beginning from stage1 checkpoint (same optimizer), total10,000 updates. CE,batch64,clip1,CPU single thread. 4 models×3 seeds=12 runs all `ok`.

## Results (medians over3 seeds)

| Model | Stage1 one-hop train acc | Val pass | Median val acc | Median val CE | Params | Test acc k4/L21 | k6/L29 | k8/L37 | Verdict | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| ARC_W28 | 0.614 | 0/3 | 0.578 | 1.087 | 1,064 | 0.557 | 0.476 | 0.423 | NOT_LEARNED | 82.17 |
| ARC_W56 | 0.739 | 0/3 | 0.561 | 1.136 | 3,696 | 0.578 | 0.488 | 0.434 | NOT_LEARNED | 95.92 |
| TFKV_D16_LR0010 (selected) | 0.774 | 0/3 | 0.773 | 1.027 | 4,724 | 0.806 | 0.649 | 0.563 | NOT_LEARNED | 77.75 |
| TFKV_D16_LR0030 | 0.995 | 0/3 | 0.812 | 1.333 | 4,724 | 0.832 | 0.692 | 0.604 | NOT_LEARNED | 77.56 |

- Gate requires val acc≥0.90 all3 seeds; none met → all NOT_LEARNED, overall `H11_RELQA_CURRICULUM_KV_COMPARISON_NOT_SUPPORTED`.
- **Curriculum effect:** one-hop stage was solved strongly by TF LR0030 (median train acc0.995, two seeds ~1.0; third0.816) but other models intermediate (TF LR0010 .774, GRU? ARC_W56 .739, ARC_W28 .614). After two-hop stage, TF LR0010 .773/.649/.563 and LR0030 .812/.692/.604 — both fail val gate and thresholds; direct-training v1 Transformer was val~.801/.809 and k8 .588/.617, so curriculum did **not** improve over direct training in this pilot. ARC remained near .56–.58 val and decays to .42–.43 k8.
- Validation selection: both TF LRs valpass0; LR0010 chosen by lower median val CE1.027<1.333 despite LR0030 higher val acc.812 and test k8 .604 vs.563.
- Measured tensors batch1: ARC state112/224 bytes constant; selected Transformer KV cache5,376(L21)/7,424(L29)/9,472(L37) bytes linear. Implementation-specific only.
- **Interpretation:** learning one-hop lookup does not automatically compose into two-hop queries at gate-level under this architecture/curriculum; partial Transformer skill persists but below thresholds, and ARC not learned. Toy only.

## Verification and limits

Independent verifier `h11rc_verify.py`: **PASS 6/6**. Pre-run manifest10 text files+dataset SHA256 `429a53f6a6ba66e6eb5c8da3c23f03964d72d353a32c6d6659bdfac76889a81b`; archive25 files /384,326 bytes full-hash checked (data1,records12,checkpoints12);12-run grid all `ok`; replay max diff0≤1e-5 with params/state/KV-cache checks, selection/verdicts/memory/ledger(12 new,prior2216,cumulative2228) recomputed. Limits: synthetic10-token one/two-hop relational QA toy,4 entities/3 relations,2000+8000 updates, trainL21/testL21/29/37, ARC widths28/56 vs one minimal2-layer relative-bias Transformer d16 with2 LRs,3 fresh seeds,CPU only; no natural language/open-domain semantics/reasoning/scaled Transformer/wall-clock efficiency or broad H11/R14/R15/final-target claim.
