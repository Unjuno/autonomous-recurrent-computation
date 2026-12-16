# ARC-AOS hypothesis ledger and source provenance

Date: 2026-12-16 (Asia/Tokyo). This ledger tracks the verification status of
the research-idea items supplied by the user and separates **verified
evidence** from **paraphrased topics** and **untested claims**.

## 1. Provenance of the three attached documents

The user attached three Markdown documents as pasted `text/plain` text. Their
full bodies were **not stored** in the session database, logs, or workspace,
and are not recoverable from this session. Only the document titles and the
topic-level notes recorded earlier in the agent's own session remain:

1. 「ARC研究：未検証アイデアの総整理」 — research-idea ledger, labels H01–H12
   (with H13–H15 referenced).
2. 「ARC — Autonomous Continuous Research Goal」 — continuous-research goal,
   labels R01–R17.
3. 「〈本論〉ARCの構造的優位性と報酬設計」 — structural advantage and reward
   design, labels H13–H15.

Consequences, stated plainly:

- Nothing below is a quotation of the original documents. Topic descriptions
  marked **paraphrased** come from the agent's session notes, not from the
  documents as verified text.
- **H03** and the individual **R01–R17** items were not recorded even as
  paraphrases; they are `UNSPECIFIED` and cannot be verified.
- Exact wording, assumptions, quantitative thresholds and claimed mechanisms
  for all H/R items need the user to re-share the three files. Until then,
  only the narrow H01 topic recorded in the notes has been tested, and every
  other item is honestly `NOT_VERIFIED`.

## 2. H01–H15 status

| Item | Topic (paraphrased where noted; exact source text unavailable) | Status | Evidence / reason |
|---|---|---|---|
| H01 | Adaptive activation can realize a pure square `u^2` in one update near the origin, where the fixed activation cannot (**paraphrased**). | **VERIFIED — narrow, zero learning** | `experiments/h01_one_step_square_v1/`, `reports/H01_ONE_STEP_SQUARE_V1.md`: fixed one-step pure square on an interval around 0 is impossible by the central-branch coefficient contradiction (`a=b` and `a^2 != b^2`); best fixed grid witness error 0.25. A2 K1 adaptive activation with width 14 realizes `u^2` on `[-0.5,0.5]` to max error `5.83e-16` in one update. Independent verifier PASS 7/7. Limits: one input, one update, bounded interval, representability only. |
| H02 | Adaptive activation quality/cost (**paraphrased**). | **PARTIAL — implementation-specific** | Phase 0 numerical verification PASS 49 checks. Phase 1 v1 exploration **FAIL** (0/12 eligible cells; selected cell `null`) because adaptive cells missed the predeclared resource gates; v1 confirmation/major NOT_RUN. Diagnostic v1 verdict `FUNCTION_EVALUATION_DOMINATED` unchanged. Kernel-v1 **PASS** but implementation/cell-specific: A2 final test 8/8 confirmation, 20/20 major at N56 nonpolynomial; cheaper 7/8 and 20/20 on the bounded acquisition metric (median paired UB 0.570 vs A0, 0.517 vs A4 in confirmation; 0.575 vs A0, 0.555 vs A4 in major), while full-6000-update median CPU remains about 1.9x baseline. Not general superiority or efficiency. |
| H03 | Not recorded in session notes. | **UNSPECIFIED — NOT_VERIFIED** | Exact claim needed from the source document. |
| H04 | Functional aggregation reward (**paraphrased**). | **NOT_VERIFIED as reward-driven** | Phase 2 fusion v1 tested *post-training parameter tying* in five fixed arms (not a learned reward). Protocol PASS under frozen width-56 A2 K1 base, K=28, four synthetic task families: selected `CAUSAL` 32/32 confirmation and 80/80 major held-out test successes; `SHAPE` 80/80, `COMBINED` 80/80, `RESOURCE` 79/80, `NONE` 0/80 on the resource condition only. This shows shape rows can be tied to half as many prototypes and recovered by 2,000 joint updates; it does **not** test a reward mechanism or show that aggregation is driven by reward. |
| H05 | Specialized circuit formation (**paraphrased**). | **NOT_VERIFIED** | No neuron/subnetwork/path specialization or circuit measure exists in any completed study. Phase 2 prototype tying inside dense `W` is not circuit formation or circuit sharing. |
| H06 | Information-movement cost and sharing (**paraphrased**). | **NOT_VERIFIED** | No information-routing, path-use or sharing measurement was performed. Phase 2 tied activation coefficients only; `W` stayed dense and freely trained. |
| H07 | Overlapping / intermediate specialists (**paraphrased**). | **NOT_VERIFIED** | Phase 2 shared prototypes retained all tested tasks after fine-tuning, but no functional overlap, specialist identity or intermediate computation was measured. |
| H08 | Basis formation (**paraphrased**). | **NOT_VERIFIED** | No basis-formation experiment. H01 only constructs a single polynomial witness; it does not show learned basis formation. |
| H09 | Composite specialization (**paraphrased**). | **NOT_VERIFIED** | No composite/specialist experiment. |
| H10 | JEPA (**paraphrased**). | **NOT_VERIFIED** | No representation-prediction or JEPA-style experiment was run. |
| H11 | Next-token prediction (**paraphrased**). | **NOT_VERIFIED** | No language-modeling/next-token experiment; Phase 1/2 tasks are synthetic regression families. |
| H12 | Inference efficiency (**paraphrased**). | **NOT_VERIFIED** | No inference-latency/MAC measurement study was preregistered or run. Phase 2's 50% activation-shape coefficient reduction is parameter/storage accounting only; per-run CPU figures compare different budgets and are not a speedup claim. |
| H13 | KV-cache-free memory (**paraphrased**). | **NOT_VERIFIED** | No memory-accounting script or empirical long-context comparison exists yet. Generic recurrent state O(N) vs transformer KV cache O(L·H·d) is background intuition, not a verification of the document's claim. |
| H14 | Reward-driven path optimization (**paraphrased**). | **NOT_VERIFIED** | No path-optimization or reward-shaping experiment beyond the prior reward-control exploratory studies, which are not mapped to this item. |
| H15 | Superiority vs Looped Transformer (**paraphrased**). | **NOT_VERIFIED** | No Looped Transformer baseline was implemented or compared. No superiority claim is made anywhere in the repository. |

## 3. R01–R17 status

The document 「ARC — Autonomous Continuous Research Goal」 lists R01–R17, but
the individual item text was not recorded in session notes and the original
attachment is unavailable. Therefore:

- All R01–R17 items: **UNSPECIFIED source text — NOT_VERIFIED at item level**.
- The repository's completed studies (Phase 0/1 v1/diagnostic/kernel-v1/Phase 2
  fusion v1 and H01) provide evidence relevant to research directions, but
  cannot be mapped to specific R-item numbers without the original text.

## 4. What is verified today

1. **Phase 2 fusion v1**: complete at all three frozen stages; 744/744 runs
   `ok`; verifier v2 **PASS 17/17**; archive manifest 3,106 files /
   153,380,197 bytes; ledger 1,244/2000. Limits and all failures/near-misses
   are preserved in `reports/PHASE2_FUSION_V1_RESULTS.md`.
2. **H01 one-step square v1**: zero-learning verification **PASS**;
   independent verifier **PASS 7/7**; manifest hashes check unchanged
   `arc/core.py`; ledger unchanged (0 new learning attempts).
3. **Prior studies** remain as previously verified and are not rewritten:
   Phase 1 v1 FAIL, diagnostic v1 `FUNCTION_EVALUATION_DOMINATED`, kernel-v1
   PASS (implementation/cell-specific), all with their original verifier
   results and preserved fail artifacts.

## 5. Unblocking exact verification

Please re-share the three original Markdown documents (or confirm the
reconstructed topics). Once their exact text is available:

1. Extract each numbered claim and its stated assumptions/thresholds.
2. Classify each as already tested, analytically decidable with zero new
   learning, or requiring a new training/comparison experiment.
3. For anything requiring training or a new implementation, write a **new
   separately preregistered version** with its own plan, config, fresh seeds,
   bounded run counter and independent verifier; never relax thresholds or
   modify frozen v1/diagnostic/kernel-v1/Phase 2 files. The remaining ledger
   budget is 2,000 − 1,244 = **756** new learning attempts.
4. Publish verified results and preserve all negative/inconclusive outcomes.

No claim of having verified the full contents of the three documents is made
until that re-share occurs.
