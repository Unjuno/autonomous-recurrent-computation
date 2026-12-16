# ARC research record — through 2026-12-15

The autonomous recurrence, bounded activation and fixed IO remain unchanged. The research objective is to optimize the training rewards, not to specify hidden computation.

- [Finite-horizon exact and directional reward control](reward_control/README.md)
- [Conflict-aware reward weights and shared-tangent time selection](reward_conflict/README.md)
- [Micro summaries](reward_conflict/micro_summary.csv)
- [Dense scaling pilot](reward_conflict/dense_summary.csv)

These are exploratory studies. Negative results and incomplete comparisons are retained. Aggregate results and selected standalone algorithms are published here; the complete run scripts, logs, datasets and checkpoints are in the separate research bundles. The artifact checksum for the new bundle is:

`0ee6343e7516dda464e3a4e42498e3753c9dbe256d9a511d6358a66be5cc0e77  ARC_REWARD_CONFLICT_20261214.zip`

The previous bundle is named `ARC_REWARD_CONTROL_20261214.zip`. Neither bundle is claimed to be downloadable from this repository.

## Reward calibration and finite-time flow

[Latest independent micro comparisons and matrix-free diagnostic](reward_calibration/README.md): 880 training runs, 320-state candidate audit, finite-time surrogate and Krylov checks. The optimizer has not yet established a dense scaling advantage.

## Adaptive residual-flow candidate selection

[Error bounds, priority refinement and independent learning pilot](reward_adaptive/README.md): 48 diagnostic states, 36 new dense runs; reduced kernel-product count but no established wall-time or scaling advantage. Architecture unchanged.

## Event-triggered reward selection

[Commitment and selection-frequency pilot](reward_trigger/README.md): 48 completed runs, 47.20% fewer kernel products than periodic flow across completed widths, but sparse flow wins at width56 and known-time fixed remains strong. Width128 incomplete. Architecture unchanged.

## Reward commitment and first-step feasibility

[Commitment and feasibility pilots](reward_commitment/README.md): 96 runs, including completed width128 comparisons; adaptive duration fails its operational gates, inexpensive reassignment beats fixed-time on 3/3 initial width128 seeds and 2/3 fresh seeds. A necessary-condition screen helps width56 but not128. Architecture unchanged; no universal or scalable superiority established.

## Ordered sequences, learning dynamics, and expressivity (2026-12-14–15)

These 12 additional studies record 950 training runs under their original study-specific counting conventions, plus six continuation segments in the length-cost study. Counts are not 950 independent observations: some experiments are extensions or paired conditions, and the amortization study includes MLP comparisons. Read the original reports for exact populations, splits, metrics, hardware, precision, and budgets.

| Study | Reported runs | Principal result and limitation |
|---|---:|---|
| [Ordered sequence pilot](sequence_pilot/README.md) | 36 | Six-symbol reversal 100% in all 18 reversal runs; miniature grammar remained weak. |
| [TinyStories checkpoint imitation](tinystories/README.md) | 40 | Teacher's stored nonbuffer weights: 3,745,984. Best tested compact coding did not match the simple frequency baseline reliably; no complete continuation. |
| [Language reward and sensitivity](language_reward/README.md) | 84 | Categorical interval rewards and sensitivity controls did not establish a robust language advantage. |
| [Conditional reward and distillation](conditional_reward/README.md) | 84 | Pair discrimination increased differences rather than correct distinctions. Fitting and unseen-template difficulties persisted. |
| [Long-horizon hold/switch](long_horizon/README_JA.md) | 54 | Output can be held while unobserved state evolves and determines later outputs. Longer horizons did not uniformly improve learning. |
| [Reverse rewards and goal hints](reverse_reward/README_JA.md) | 216 | Reversed generation and suffix curricula were distinct interventions; confirmation did not establish superiority. Hints can introduce dependence. |
| [Fitting versus generalization](fit_diagnosis/README_JA.md) | 88 | With one preparation step, all five confirmation pairs learned both regular and shuffled 64-example mappings perfectly on training; regular targets generalized, shuffled targets did not. |
| [Multi-output amortization](amortization/README.md) | 54 | 8/16 outputs acquired robustly in specified settings; one 32-output success. Same-trajectory restart baseline 18.73x slower in that example; direct MLP faster on the simple 8-output task. |
| [Sequence length and training cost](length_cost/README.md) | 18 + 6 continuation segments | 8/16/32-output median first gate 2,000/3,500/38,000 updates; final 32-output gate 2/3, one censored. Matching path length and selected outputs separates constraint-count effects. |
| [Depth, expressivity and conditioning](expressivity/README.md) | 42 | Depth separates exact representability, but more recurrence is not always best at matched training compute. |
| [Width and acquisition speed](width_learning/README.md) | 24 | Wider students acquired already-realizable targets in fewer updates; improvement was not monotone at matched MAC budget. |
| [Analytic witnesses and acquisition difficulty](analytic_difficulty/README.md) | 210 | Fixed-horizon power targets have exact depth 2/3/4/5; observed learning costs increase strongly in this family, unlike a two-edge high-degree witness. |

## Integrated theory and research direction

- [Scaling, path candidates, local expressivity, and conditional sharing](../theory/scaling.md)
- [Current research assessment in Japanese](../docs/research-synthesis-ja.md)
- [Current roadmap and acceptance criteria](../docs/roadmap.md)
- [Archive checksums and inventory](../reproducibility/archive-inventory.md)

The new study directories contain reports, available plans and selected CSV/JSON results. These are text exports from the saved sources (CSV extraction may normalize headers, indices, numeric formatting and final newlines); the source bundles remain authoritative for full precision, exact scripts, logs, data and checkpoints. No original teacher checkpoint or large model archive is uploaded to GitHub. The December 15 repository organization is not a new training sweep. Only the supplementary first-order construction check is newly executed. No claim of general language-model equivalence, causal shared subcircuit formation, or Transformer superiority follows.


## Nonlinear coefficient capacity and compositional transfer (2026-12-15 follow-up)

[Full report and reproducible code](nonlinear_reuse/README.md): 198 predeclared main-study training segments plus a fresh 35-segment linear-source control (233 segments, not independent observations). New exact terminal quadratic-capacity theorem, finite-field certificates reaching all dense parameter dimensions through four Hessian observations at N=14/16/28, and shared quadratic-feature dimension proofs. Related-square pretraining accelerated the fixed fourth-power target in specified controls, but total cost depended on the cohort; target-only transfer lost the old function, and unrewarded eighth-power continuation failed in all154 main acquisition segments. Fixed architecture and dense student training unchanged. Complete weights/data/checkpoints are in the separate ARC_NONLINEAR_REUSE_20261215.zip, not claimed to be hosted in this repository.

## Adaptive self-organization (2026-12-16, ARC-AOS Phase 1)

[Phase 1 exploration and diagnostic](../research/adaptive_self_organization/STATUS.json): preregistered 180-run comparison of fixed original activation (A0/A4) versus compact-spline adaptive activations (A1–A3) on widths 14/28/56 and four task families. Exploratory gate **FAIL** (0/12 eligible cells; A2 quality 36/36 but 0/36 certified cheaper pairs vs each baseline, median full CPU 7.94x A0 / 7.33x A4; confirmation and Phase 2 NOT_RUN for v1; 180/2000 learning ledger). A separately preregistered zero-new-learning diagnostic found the failure is function-evaluation dominated: median fitted per-update CPU ratio A2/A0 5.15, A2 training-step microbenchmark 7.15x A0 with spline-basis evaluation 87.6% of the adaptive step, scheduled-check components 17.65x A0. Reports: [exploration](../research/adaptive_self_organization/reports/PHASE1_RESULTS.md) and [diagnostic](../research/adaptive_self_organization/reports/PHASE1_DIAGNOSTIC_V1_RESULTS.md). Original `arc/core.py` unchanged; no circuit-sharing, compute-efficiency, or Transformer claims.

[Separately preregistered Phase 1 kernel v1 (K1 local-support cubic kernel)](../research/adaptive_self_organization/reports/PHASE1_KERNEL_V1_RESULTS.md): mathematically equivalent kernel (pre-run max forward diff 2.18e-15 over 108 v1 checkpoints), fresh data/model seeds, 320 new runs (cumulative ledger 500/2000). Exploration gate PASS (2/12 eligible cells, selected N56 nonpolynomial), fresh 8-seed confirmation PASS (A2 final test 8/8; median paired upper-bound CPU ratio 0.570 vs A0, 0.517 vs A4; 7/8 cheaper each), fresh 20-seed major confirmation PASS (20/20 final test; 20/20 cheaper each; median upper bound 0.575 vs A0, 0.555 vs A4). Verifier v3 PASS 20/20; prior verifier-only FAIL artifacts preserved. Result is implementation/cell-specific acquisition-CPU evidence only: A2 full-6000-update median CPU remains ~1.9x baseline, baselines were censored at 6000, and the result does not rescue v1, authorize Phase 2, or establish circuit sharing or hardware-independent efficiency. Complete 8,966-file archive manifest published; pre-run freeze unchanged.

[Separately preregistered Phase 2 fusion v1 (K=28 activation-shape prototype tying)](../research/adaptive_self_organization/reports/PHASE2_FUSION_V1_RESULTS.md): 744 new runs (72 exploration + 192 confirmation + 480 major), all `ok`, cumulative ledger 1,244/2000. Exploration gate PASS (4/5 arms eligible; `NONE` cannot meet the 30% resource gate; selected `CAUSAL`), fresh 8-seed confirmation PASS (selected 32/32, 8/8 per family), fresh 20-seed major confirmation PASS (selected 80/80, 20/20 per family; worst test task NMSE 0.004745, retention 0.013085). Activation-shape coefficients halved (448 -> 224; metadata bytes 3,584 -> 1,848, 48.4%); total W+shape 3,584 -> 3,360. `SHAPE`/`CAUSAL`/`COMBINED` also passed 80/80 in major; uninformed `RESOURCE` 79/80 (one `mixed` task-gate failure at 0.011734); `NONE` 0/80 on resource only. Verifier v2 PASS 17/17 after preserving the v1 verifier field-name FAIL. Limit: one width/K/task suite/CPU backend; causal grouping is not shown necessary or superior; prototype tying is not circuit sharing or functional specialization; the resource saving is parameter/storage only, with no runtime-speedup claim; no Phase 3 authorization. Complete 3,106-file archive manifest published; pre-run freeze unchanged.

[Zero-learning H01 one-step-square verification](../research/adaptive_self_organization/reports/H01_ONE_STEP_SQUARE_V1.md): with width 14, one scalar input `h0[0]=u/2`, one update and readout `(h[12]-h[13])/sqrt(2)`, the fixed bounded activation cannot output pure `u^2` on an interval around 0 (central-branch coefficient contradiction; best 201x201 grid witness max error 0.25), while the A2 K1 adaptive activation outputs `u^2` on `[-0.5,0.5]` to max error 5.83e-16. Independent verifier PASS 7/7, manifest 7 hashes (including unchanged `arc/core.py`), 0 new learning attempts (ledger remains 1,244/2000). Limit: representability witness only, one input/one update/bounded interval; no training, cost, sharing or superiority claim. Existing `theory/expressivity.md` and `research/analytic_difficulty` prove the fixed-readout pure-power minimal horizon `T = 1 + log2(d)` (`T>=2` for the square) with an attaining six-edge witness.

[Zero-learning H13 memory accounting verification](../research/adaptive_self_organization/reports/H13_MEMORY_ACCOUNTING_V1.md): for the formula `M_KV=2*L*S*D_KV*b`, `M_ARC=N*b` with `L=32, S=32768, D_KV=1024, N=4096, b=2`, the Transformer KV cache is exactly 4,294,967,296 bytes = 4.00 GiB and ARC persistent state 8,192 bytes = 8.0 KiB (ratio 524,288x); across `S={1024,4096,32768,131072}`, KV is linear in `S` and ARC bytes constant, so conditional `O(S)` vs `O(1)` holds under batch 1, one state vector, equal precision and the stated exclusions. Independent verifier PASS 7/7, manifest 7 hashes, 0 new learning attempts. Limit: arithmetic/unit and conditional persistent-state scaling only; no language model, equal quality, long-context retrieval/memory, inference-time/MAC or fixed-capacity information-limit verification. [R11 source check](../research/adaptive_self_organization/reports/R11_SOURCE_CHECK_2026_12_16.md): arXiv:2610.39302v1 "Proving and Improving the Platonic Representation Hypothesis with JEPAs" (Balestriero & LeCun, 29 Oct 2026) exists and matches the citation; ideal spectral-JEPA theorem assumptions recorded (shared positives, injective rendering, population optima, uniqueness up to rotation, spectral gap; identity predictor, learned predictors not covered). No independent re-proof and no ARC JEPA experiment; adaptation remains NOT_VERIFIED.

[Zero-learning H12/R13 inference-cost measurement (NEGATIVE for frozen K1)](../research/adaptive_self_organization/reports/H12_INFERENCE_COST_V1.md): 280 frozen kernel-v1 checkpoints (100 major selected-cell + 180 exploration width-scaling) timed on frozen test batches, B=2048, horizon 6, single-thread FP64 CPU, 5 blocks; independent verifier v2 PASS 9/9 (v1 FAIL only on missing top-level `new_learning_attempts` in result.json; both v1 fail and attempt1 width-map error preserved). Decision **`H12_INFERENCE_COST_NOT_REDUCED`**: major N56 median CPU/ex A0 8.901 µs, A1 12.716, A2 12.716, A3 12.716, A4 7.629; paired CPU ratio A2/A0 1.4286 (0/20 cheaper), A2/A4 1.6667 (0/20), A2/A1 1.0 (9/20); test pass A2/A1 20/20, A0/A3/A4 0/20; dense MAC/ex 18,816 (N56) / 21,600 (N60); stored entries A2 3,584 vs A1 3,144, A0 3,136. Limit: one machine/batch/backend, no Transformer or other architecture baseline, no equal-quality fixed baseline, dense MACs exclude activation/spline cost, no spline-to-polynomial test, no training.

[Hypothesis ledger — exact source re-shared 2026-12-16](../research/adaptive_self_organization/HYPOTHESIS_LEDGER.md): the three source documents were re-shared as full text on 2026-12-16 and the ledger is rewritten against their exact claims (H01–H15, R01–R17, final targets). H01 exact core and H13 memory arithmetic are narrowly verified (each independent verifier PASS 7/7); H12 is tested and NEGATIVE for frozen K1 inference (verifier PASS 9/9 v2); H02 is partial/implementation-specific; H04/R04 is only a narrow non-reward Phase 2 tying analogue; R11 source check done; most remaining H/R items are NOT_VERIFIED; all final performance targets (parameters <=1/10, inference MACs <=1/10, measured inference speed >=3x, cumulative computation reuse, autonomous formation) are NOT_ACHIEVED/NOT_MEASURED, and the source document itself marks H13 capability and H15 comparisons unverified. Remaining learning ledger budget 756/2000; any new training study requires a new separately preregistered version.

[Repository-wide verification](../research/adaptive_self_organization/reports/ALL_WORK_VERIFICATION.md): PASS 39/39 zero-new-learning checks — unchanged `arc/core.py`, all frozen text manifests (phase 1, diagnostic, kernel v1, Phase 2, H01, H13, H12), dataset/pre-run raw hashes, full external archive hash/size check of 17,114 files / 805,588,145 bytes with 0 mismatches, prior verifier records (H01 and H13 each 7/7; H12 9/9 v2), ledger 1,244/2000 (H01/H13/H12 add 0), all repository JSON parsing, and relative links in authored/edited docs. This verifies artifact integrity and recorded results; it does not re-run the 1,244 training attempts or re-prove the R11 paper.
