# H11/R14/R15 synthetic two-hop relational composition QA with tuned KV-cache Transformer v1

Status: **COMPLETE — `H11_RELQA_KV_COMPARISON_NOT_SUPPORTED`; all four models `NOT_LEARNED` under frozen3/3 validation accuracy≥0.90 gate; Transformer learned partially (~.80 val/k4, .65 k6, .59–.62 k8) while ARC stayed ~.55; independent verifier PASS 6/6.** New learning attempts **12**; cumulative ledger **2,162** under user-authorized no-fixed-cap phase.

Fresh data seed2026127600, model seeds2026127601–7603. New synthetic two-hop relational composition QA: vocab10 (entities E0–E3=0..3, relations R0–R2=4..6, SEP7, ASK8, END9). Story has k facts `[SUBJ,REL,OBJ,SEP]`; later facts overwrite earlier transition for same(subject,relation). Query `[ASK,start,rel_a,rel_b,END]` asks entity reached by composing latest transition start--rel_a-->mid then mid--rel_b-->target; (start,rel_a,rel_b) uniformly sampled among valid two-hop queries in generated story. Story length4k+5. Train k=4 (L21,2048 rows), validation k=4 (L21,512), test k=4/6/8 (L21/29/37,1024 each). Train target counts [529,511,482,526], test k4 [274,247,242,261], k6 [253,256,261,254], k8 [240,265,245,274]. CE training8000 updates,batch64,clip1.0,CPU single thread;4 models×3 seeds=12 runs all `ok`.

- `ARC_W28`, `ARC_W56`: `StoryRNN` fixed-state dense W, learned embedding10×width, fixed pair-difference readout `(h0−h1,h2−h3,h4−h5,h6−h7)/sqrt2`, params1064/3696, state bytes112/224, lr0.003.
- `TFKV_D16_LR0010`, `TFKV_D16_LR0030`: `StoryTransformerClassifier` wrapping `CausalTransformerValueLM` (vocab10,out4,d16,nhead2,ff32,nlayers2,max_rel8, real incremental KV cache), params4724, LR validation-selected by highest val pass count, lower median val CE, fixed order LR0010/LR0030.

## Results (medians over3 seeds)

| Model | Val pass | Median val acc | Median val CE | Params | Test acc k4/L21 | k6/L29 | k8/L37 | Verdict | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| ARC_W28 | 0/3 | 0.555 | 1.121 | 1,064 | 0.569 | 0.444 | 0.441 | NOT_LEARNED | 67.44 |
| ARC_W56 | 0/3 | 0.580 | 1.135 | 3,696 | 0.576 | 0.470 | 0.441 | NOT_LEARNED | 76.94 |
| TFKV_D16_LR0010 (selected) | 0/3 | 0.801 | 0.738 | 4,724 | 0.799 | 0.653 | 0.588 | NOT_LEARNED | 62.16 |
| TFKV_D16_LR0030 | 0/3 | 0.809 | 1.370 | 4,724 | 0.794 | 0.659 | 0.617 | NOT_LEARNED | 62.41 |

- Frozen gate requires final val accuracy≥0.90 on all3 seeds for `LEARNED`. None of four models met it → all `NOT_LEARNED`; overall `H11_RELQA_KV_COMPARISON_NOT_SUPPORTED`.
- **Partial learning nuance:** both Transformer LRs substantially beat chance (4-class chance0.25) and ARC, reaching val~0.80, test k4~0.79–0.80, k6~0.65, k8~0.59–0.62, but failed frozen val gate0.90 and test thresholds k6≥0.75,k8≥0.65. This two-hop composition relational task was harder than prior latest-location story QA; Transformer shows partial compositional skill but not threshold-level learning, ARC stays near 0.55 val and decays toward chance with longer stories (k8~0.44).
- Validation-only selection: both TF LRs have val pass0/3; LR0010 selected because lower median val CE0.738<1.370, even though LR0030 has slightly higher median val acc0.809 vs0.801 and higher k8 test0.617 vs0.588. This illustrates CE-vs-accuracy tie-break sensitivity under frozen selection.
- Measured tensors batch1: ARC fixed state112/224 bytes constant; selected Transformer KV cache5,376(L21)/7,424(L29)/9,472(L37) bytes linear. Implementation-specific bytes only.
- Accuracy/CE all below desired thresholds; no support claim despite Transformer partial progress.

## Verification and limits

Independent verifier `h11rel_verify.py`: **PASS 6/6**. Pre-run manifest10 text files+dataset SHA256 `8beb1d9f221905272ba05f0ec9232f9dd4486a9ea59650b50c8f5aaa2069de85`; archive25 files /361,764 bytes full-hash checked (data1, records12, checkpoints12);12-run grid all `ok`; replay max diff0≤1e-5 with params/state/KV cache bytes verified; selection, model/overall verdicts, memory comparison and ledger(12 new, prior2150, cumulative2162) recomputed. Limits: synthetic10-token two-hop relation-composition QA toy,4 entities/3 relations, trainL21/testL21/29/37, ARC widths28/56 vs one minimal2-layer relative-bias Transformer d16 with2 LRs,3 fresh seeds,8000 updates, CPU only; no natural language, open-domain semantics/reasoning, scaled Transformer, wall-clock efficiency or broad H11/R14/R15/final-target claim.
