# H11/R14/R15 two-hop relational composition QA with tuned KV-cache Transformer v1 — result report

Date: 2026-12-17 (Asia/Tokyo). Prereg: `../preregistration/H11_RELQA_V1.md`; experiment: `../experiments/h11_twohop_relqa_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H11_RELQA_KV_COMPARISON_NOT_SUPPORTED`; all four models `NOT_LEARNED` under frozen3/3 val acc≥0.90 gate; independent verifier PASS 6/6; new attempts12; cumulative ledger2,162.

Fresh data seed2026127600, model seeds2026127601–7603. New synthetic two-hop relation composition QA vocab10 (entities0–3, relations4–6, SEP7, ASK8, END9). Story k facts `[SUBJ,REL,OBJ,SEP]` with latest-fact transition overwrite; question `[ASK,start,rel_a,rel_b,END]` asks entity reached by composing two latest transitions; query sampled among valid two-hop queries. Train k4 L21/2048, val L21/512, test k4/6/8 L21/29/37/1024. CE training8000 updates,batch64,clip1,CPU single thread;4 models×3 seeds=12 runs all ok.

- ARC_W28/ARC_W56: StoryRNN fixed-state params1064/3696 state112/224 bytes lr.003.
- TFKV_D16_LR0010/LR0030: StoryTransformerClassifier d16/nhead2/ff32/2layers/max_rel8 params4724 with real KV cache; validation selection highest val pass, lower median val CE, fixed order.

## Results (medians over3 seeds)

| Model | Val pass | Median val acc | Median val CE | Params | Test acc k4/L21 | k6/L29 | k8/L37 | Verdict | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| ARC_W28 | 0/3 | 0.555 | 1.121 | 1,064 | 0.569 | 0.444 | 0.441 | NOT_LEARNED | 67.44 |
| ARC_W56 | 0/3 | 0.580 | 1.135 | 3,696 | 0.576 | 0.470 | 0.441 | NOT_LEARNED | 76.94 |
| TFKV_D16_LR0010 selected | 0/3 | 0.801 | 0.738 | 4,724 | 0.799 | 0.653 | 0.588 | NOT_LEARNED | 62.16 |
| TFKV_D16_LR0030 | 0/3 | 0.809 | 1.370 | 4,724 | 0.794 | 0.659 | 0.617 | NOT_LEARNED | 62.41 |

- Gate requires final val acc≥.90 all3 seeds; none met → all NOT_LEARNED, overall `H11_RELQA_KV_COMPARISON_NOT_SUPPORTED`.
- Partial Transformer learning: far above 4-class chance .25 and ARC, val~.80, test k4~.79–.80, k6~.65, k8~.59–.62, but failed val gate .90 and thresholds k6≥.75/k8≥.65. Two-hop composition harder than latest-location story QA; partial skill but no threshold support.
- ARC near .55 val and test decays with length (k4 .57, k6 .45, k8 .44), not length-general.
- Selection nuance: both TF LRs valpass0/3; LR0010 picked by lower median val CE .738<1.370, despite LR0030 slightly higher val acc .809 vs .801 and k8 test .617 vs .588. Frozen CE tie-break determines selected model; neither meets support.
- Tensor memory batch1: ARC state112/224 bytes constant; selected TF KV cache5,376(L21)/7,424(L29)/9,472(L37) bytes linear. Implementation-specific only.
- Limits: synthetic10-token two-hop QA toy,4 entities/3 relations, trainL21/testL21/29/37, ARC widths28/56 vs one minimal2-layer relative-bias Transformer d16 with2 LRs,3 fresh seeds,8000 updates,CPU only; no natural language/open-domain semantics/reasoning/scaled Transformer/wall-clock efficiency or broad H11/R14/R15/final-target claim.

## Verification and artifacts

- Independent verifier `src/h11rel_verify.py`: **PASS 6/6** (`experiments/h11_twohop_relqa_v1/verification.json`):10 pre-run text hashes+dataset SHA256 `8beb1d9f221905272ba05f0ec9232f9dd4486a9ea59650b50c8f5aaa2069de85`; archive25 files/361,764 bytes full hashes(data1,records12,checkpoints12);12-run grid all ok; replay max diff0≤1e-5 with params/state/KV cache bytes checks; selection/verdict/memory/ledger(12 new,prior2150,cumulative2162) recomputed.
- Code: `src/h11rel_freeze.py`, `src/h11rel_runner.py`, `src/h11rel_archive_manifest.py`, `src/h11rel_verify.py`, reused frozen`h11_story_model.py`/`h11_kv_transformer_model.py`/`h11_assoc_model.py`; config `configs/h11_twohop_relqa_v1.json`; prereg `preregistration/H11_RELQA_V1.md`; experiment `experiments/h11_twohop_relqa_v1/`; external archive `~/ARC_Library/ARC_AOS_h11_twohop_relqa_v1`.
- Limits: synthetic10-token two-hop QA toy,4 entities/3 relations, trainL21/testL21/29/37, ARC widths28/56 vs one minimal2-layer Transformer d16/2 LRs,3 fresh seeds,8000 updates,CPU only; no natural language/open-domain semantics/reasoning/scaled LLM/wall-clock efficiency or broad H11/R14/R15/final-target claim. Prior broad claims remain NOT_VERIFIED.
