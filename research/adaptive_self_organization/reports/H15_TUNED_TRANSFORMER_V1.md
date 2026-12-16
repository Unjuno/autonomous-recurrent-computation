# H15/R16/R17 tuned 2-layer Transformer multi-task pilot v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H15_TUNED_TRANSFORMER_V1.md`; experiment: `../experiments/h15_tuned_transformer_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdicts:** `H15_TUNED_TF2L_ARC_QUALITY_NOT_SUPPORTED`; `H15_TUNED_TF2L_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`; verifier PASS 6/6; new attempts 36; ledger 1,661/2000 (remaining 339).

Fresh data seed 2026125500, model seeds 2026125501–5503; polynomial/nonpolynomial tasks, raw train2048/val512/test2048, horizon6, 6000 updates, batch32, CPU single thread. 6 configs ×2 tasks ×3 seeds=36 runs all `ok`. Models: ARC_N14/N28 (params308/1008, MAC1176/4704); new Transformer2LBaseline (2 layers, d_model16, nhead2, ff32, GELU pre-LN, dropout0, learned linear embedding2→16 + learned positional embedding length6, scalar head at steps2/4/6; params4609, analytic MAC24,816) with LR grid {0.0001,0.0003,0.001,0.003}; validation-only selection per task (test untouched). Prior H15 Transformer baselines repeated identical tokens without positional information, making all positions permutation-identical despite 3 distinct outputs; this new model fixes that limitation.

## Selected comparison (medians across 3 seeds)

| Task | Model | Val pass | Test pass | Median test NMSE | Params | MAC/ex |
|---|---|---:|---:|---:|---:|---:|
| polynomial | ARC_N28 | 3/3 | 3/3 | **0.0003877** | 1008 | 4704 |
| polynomial | TF2L_D16_LR0030 (selected) | 3/3 | 3/3 | 0.0009815 | 4609 | 24816 |
| nonpolynomial | ARC_N28 | 3/3 | 3/3 | 0.001257 | 1008 | 4704 |
| nonpolynomial | TF2L_D16_LR0010 (selected) | 3/3 | 3/3 | **0.0006290** | 4609 | 24816 |

- All LR candidates mostly passed: polynomial all 4 LRs 3/3; nonpolynomial LR0001 2/3, LR0003/0010/0030 3/3. Validation-selected LR0030 polynomial, LR0010 nonpolynomial. Unlike prior structurally constrained no-positional Transformer baselines, this tuned model genuinely learns both tasks.
- Prereg criteria ARC_N28 vs selected TF: polynomial quality true (3≥3 pass, .000388≤.000982; params/MAC smaller true); nonpolynomial quality false (3≥3 pass but .001257>.000629; params/MAC smaller true). Overall requires both tasks → quality NOT_SUPPORTED, param/MAC efficiency NOT_SUPPORTED.
- Result nuance: ARC_N28 is better on polynomial at much smaller params/MAC; tuned 2-layer Transformer with positional embeddings is better in median NMSE on nonpolynomial under this small fixed budget, so broad ARC superiority does not hold across these two tasks.
- Verifier PASS 6/6: pre-run 9 hashes + dataset SHA `01b69d9d518070c18721264638b0dc4a780f3a8b07d524bb97e8a71ffa16fccf`; 73-file archive/1,189,491 bytes full hash; 36-run grid/records; checkpoint replay ARC/PyTorch max abs diff1.04e-8 (≤1e-6); summary/selection/criteria/verdict/ledger recomputed. No failure occurred.
- Limits: two synthetic tasks, 3 seeds, one 2-layer d16 architecture, 4-point LR grid, ARC widths14/28 fixed lr, 6000 updates, CPU/NumPy-vs-PyTorch timing confounded. No modern LLM/Mamba/RWKV/S6/multi-width Transformer scaling/language/KV-cache/theorem or broad H15/R16/R17/final-target claim.
