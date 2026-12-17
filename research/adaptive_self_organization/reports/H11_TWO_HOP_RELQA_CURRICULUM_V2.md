# H11/R14/R15 two-hop relational QA with one-hop→two-hop hybrid curriculum v2 — result report

Date: 2026-12-17 (Asia/Tokyo). Prereg: `../preregistration/H11_RELQA_CURRICULUM_V2.md`; experiment: `../experiments/h11_twohop_relqa_curriculum_v2/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H11_RELQA_CURRICULUM_KV_COMPARISON_NOT_SUPPORTED`; all four models `NOT_LEARNED` under frozen3/3 validation≥0.90 gate; independent verifier PASS 6/6; new attempts12; cumulative ledger2,228.

Fresh data seed2026127900, model seeds2026127901–7903. Vocab10 synthetic relation QA: stage1 one-hop `[ASK,start,rel,END]` target entity,2048 examples,k4,2000 updates; stage2 two-hop `[ASK,start,rel_a,rel_b,END]` with valid latest-fact path, train2048/val512 L21, test k4/6/8 L21/29/37/1024,8000 updates, total10,000; CE,batch64,clip1,CPU single thread.4 models×3 seeds=12 runs all ok.

## Results (medians over3 seeds)

| Model | Stage1 one-hop train acc | Val pass | Median val acc | Median val CE | Params | Test acc k4/L21 | k6/L29 | k8/L37 | Verdict | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| ARC_W28 | 0.614 | 0/3 | 0.578 | 1.087 | 1,064 | 0.557 | 0.476 | 0.423 | NOT_LEARNED | 82.17 |
| ARC_W56 | 0.739 | 0/3 | 0.561 | 1.136 | 3,696 | 0.578 | 0.488 | 0.434 | NOT_LEARNED | 95.92 |
| TFKV_D16_LR0010 selected | 0.774 | 0/3 | 0.773 | 1.027 | 4,724 | 0.806 | 0.649 | 0.563 | NOT_LEARNED | 77.75 |
| TFKV_D16_LR0030 | 0.995 | 0/3 | 0.812 | 1.333 | 4,724 | 0.832 | 0.692 | 0.604 | NOT_LEARNED | 77.56 |

- Gate val≥.90 all3 seeds not met by any model → all NOT_LEARNED, overall `H11_RELQA_CURRICULUM_KV_COMPARISON_NOT_SUPPORTED`.
- Stage1 one-hop TF LR0030 nearly solved (median train acc.995; seeds .995/1.0/.816), but stage2 two-hop still only val.812/test k6 .692/k8 .604. Other models stage1 .614–.774. Curriculum did not improve Transformer over direct-training v1 (~.801/.809 val, k8 .588/.617); ARC near chance and decays with length.
- Both TF LRs valpass0; LR0010 selected via lower median val CE1.027<1.333 though LR0030 higher acc.812/k8.604.
- Tensor memory batch1: ARC state112/224 constant; selected Transformer KV cache5,376/7,424/9,472 bytes L21/29/37 linear.
- One-hop lookup learning does not automatically compose into two-hop gate-level capability in this pilot. Synthetic toy only; no natural language/open semantics/scaled LLM claim.

## Verification and artifacts

- Independent verifier `src/h11rc_verify.py`: **PASS 6/6** (`experiments/h11_twohop_relqa_curriculum_v2/verification.json`):10 pre-run text hashes+dataset SHA256 `429a53f6a6ba66e6eb5c8da3c23f03964d72d353a32c6d6659bdfac76889a81b`; archive25 files/384,326 bytes full hashes(data1,records12,checkpoints12);12-run grid all ok; replay max diff0≤1e-5 with params/state/KV cache checks; selection/verdicts/memory/ledger(12 new,prior2216,cumulative2228) recomputed.
- Code: `src/h11rc_freeze.py`, `src/h11rc_runner.py`, `src/h11rc_archive_manifest.py`, `src/h11rc_verify.py`, reused frozen`h11_story_model.py`/`h11_kv_transformer_model.py`/`h11_assoc_model.py`; config `configs/h11_twohop_relqa_curriculum_v2.json`; prereg `preregistration/H11_RELQA_CURRICULUM_V2.md`; experiment `experiments/h11_twohop_relqa_curriculum_v2/`; external archive `~/ARC_Library/ARC_AOS_h11_twohop_relqa_curriculum_v2`.
- Limits: synthetic10-token one/two-hop relational QA toy,4 entities/3 relations,2000+8000 updates, trainL21/testL21/29/37, ARC widths28/56 vs one minimal2-layer Transformer d16 with2 LRs,3 fresh seeds,CPU only; no natural language/open-domain semantics/reasoning/scaled LLM/wall-clock efficiency or broad H11/R14/R15/final-target claim. Prior broad claims remain NOT_VERIFIED.
