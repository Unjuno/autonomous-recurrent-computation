# ARC-AOS hypothesis ledger — exact source re-shared 2026-12-16

Date: 2026-12-16 (Asia/Tokyo). This ledger maps the three research documents
re-shared by the user on 2026-12-16 to concrete repository evidence:

1. 「ARC研究：未検証アイデアの総整理」 — ideas H01–H12 and the research
   priority list.
2. 「ARC — Autonomous Continuous Research Goal」 — goals R01–R17, final
   performance targets, autonomous research cycle and constraints.
3. 「〈本論〉ARCの構造的優位性と報酬設計」 — structural comparison, H13–H15,
   and reward-design proposal.

Status vocabulary:

- **VERIFIED** — proved mathematically or checked by a completed independent
  artifact/experiment whose verification PASSed.
- **PARTIAL** — a narrow component has verified evidence, while the full
  stated hypothesis is not established (limits are stated).
- **NOT_VERIFIED** — no completed test or the existing evidence does not test
  the claim. This is not a refutation unless explicitly said.
- **NOT_ACHIEVED** — a stated target has not been attained or measured.

All claims below are claim-level summaries of the re-shared text, not
quotations of every sentence. No threshold, seed, arm or pass criterion of any
frozen study was changed. No new training was run for this ledger; all new
checks are zero-learning.

## 1. H01–H15 result table

| ID | Claim in the source documents (summary) | Status | Evidence and limits |
|---|---|---|---|
| **H01** | Activation-function suitability changes which computations are easy/hard and the required internal length. Known result: adaptive activation realizes pure `u^2` exactly near the origin in one step, whereas original ARC needed at least two steps. | **PARTIAL — exact narrow core verified** | **Verified core:** `h01_one_step_square_v1` (independent verifier PASS 7/7, zero learning): fixed activation cannot produce pure `u^2` on an interval around 0 in one update (central-branch coefficient contradiction; best grid witness max error 0.25); A2 K1 adaptive activation achieves `u^2` on `[-0.5,0.5]` in one update with max error `5.83e-16` (width 14, one scalar input `h0[0]=u/2`, readout `(h[12]-h[13])/sqrt(2)`). **Minimum two steps for fixed:** `theory/expressivity.md` and `research/analytic_difficulty/README.md` prove the exact minimal horizon `T = 1 + log2(d)` for pure powers with the fixed differential readout (`T>=2` for `d=2`) and give the six-edge witness attaining `T=2`. **Not yet verified:** a general theorem/ordering of difficulty changes across activations, widths and optimization conditions. |
| **H02** | KAN-type adaptive activation: learn per-neuron activation functions so each neuron acquires needed operation properties; current implementation is a node-wise learnable spline correction, not KAN itself. | **PARTIAL — implementation-specific** | Phase 0 numerical verification PASS 49 checks. Phase 1 v1 exploration **FAIL** (0/12 eligible cells; A2 quality 36/36 but resource gates missed; selected cell `null`); diagnostic v1 verdict `FUNCTION_EVALUATION_DOMINATED` (basis evaluation dominates cost). Kernel-v1 (separate preregistration, K1 local cubic kernel) **PASS** at selected N56 nonpolynomial, implementation/cell-specific: A2 final test 8/8 confirmation, 20/20 major; cheaper 7/8 and 20/20 on acquisition metric (median paired upper-bound CPU ratio 0.570 vs A0, 0.517 vs A4 confirmation; 0.575/0.555 major), while full-6000-update median CPU remains about 1.9x baseline. No general efficiency or KAN-equivalence claim. |
| **H03** | Intermittent structural plasticity: free exploration early, freeze when stable, re-optimize only on new tasks/degradation; initial exploration, fixation, anomaly detection, re-adaptation. | **TESTED — NEGATIVE for simple time-scheduled freezing; broader plasticity NOT_VERIFIED** | `h03_intermittent_plasticity_v1` (36 fresh runs, verifier PASS 7/7): width-14 K1 A2, 6,000 updates, 4 families × 3 seeds. ALWAYS 12/12 test pass, median final mean test NMSE 0.000204; FROZEN_AFTER_1000 (c frozen after 1000, W still trained) 10/12 pass, median 0.001677, paired ratio median 4.075; PERIODIC_1000 (re-adapt c 3001–4000) 11/12 pass, median 0.000533. Predeclared support criteria all failed → `H03_INTERMITTENT_PLASTICITY_NOT_SUPPORTED`. Training CPU median modestly lower (FROZEN 3.008 s vs ALWAYS 3.391 s) but quality worse. Time-scheduled only, no anomaly detector; other intermittent designs remain open. |
| **H04** | Functional aggregation reward: reward reducing duplicated same-function computation; activation-shape similarity alone is not sufficient; evaluate actual computational dependency and causal function. | **NARROW PROXY SUPPORTED; circuit-level causal aggregation NOT_VERIFIED** | `h04_h06_aggregation_cost_v1` (48 fresh runs, verifier PASS 7/7): CAUSAL_AGG (λ=1.0 similarity-weighted coefficient-row penalty using stop-gradient state-ablation profiles refreshed every 500 updates) achieved 12/12 test pass and median weighted coefficient RMS 0.0129 vs BASELINE 0.3482 (~27× lower) → `H04_CAUSAL_AGGREGATION_SUPPORTED`. **Nuance:** SHAPE_AGG control reached even lower dispersion 0.0071 but failed one nonpolynomial run (11/12); causal weighting's advantage is at most one-run robustness, not proven specificity. Phase 2 fusion v1 remains a separate non-reward tying result (CAUSAL 32/32 confirm, 80/80 major; RESOURCE 79/80). Neither establishes circuit-level causal aggregation or specialist sharing. |
| **H05** | Specialist circuits form autonomously according to computational demand; no explicit MoE router or predefined experts; conditions for formation/non-formation. | **TESTED — NEGATIVE output-specialization probe; autonomous formation NOT_VERIFIED** | `h05_circuit_specialization_v1` (zero learning, verifier PASS 8/8): single-neuron state ablation in 12 frozen kernel-v1 A2 width-56 models (4 families × 3 seeds, 54 hidden neurons, 3 outputs). 0/12 models met the preregistered output-specialization criterion; median top-10 top-contributor intersection 3.833 vs random expectation 1.852 (ratio 2.07, outputs share *more* top neurons than chance); median effective neurons 26.29/54; every hidden neuron had positive mean impact. No evidence of output-selective specialist neurons in these models. Autonomous circuit formation remains NOT_VERIFIED; single-neuron probe limits apply. |
| **H06** | Information-movement cost with shared specialist circuits: compare duplication vs transport cost; share circuits when total cost is lower; operational definition of movement cost in fully connected ARC is the key unresolved problem. | **NARROW WIRING PROXY TESTED; full movement-cost/sharing hypothesis NOT_VERIFIED** | `h04_h06_aggregation_cost_v1` (48 fresh runs, verifier PASS 7/7): MOVE_COST (μ=0.1 × mean|Wij| dense wiring proxy) achieved 12/12 test pass and median w L1 mass 0.1043 vs BASELINE 0.2246 (~54% lower), test mean NMSE 0.000200 vs 0.000130 → `H06_WIRING_PROXY_REDUCED`. Profile L1 distance increased (0.8295 vs 0.6629). This only shows an L1 dense-wiring penalty reduces mean|W| while passing gates; it does not define duplicated-circuit vs transported-information economics, demonstrate shared circuits, or solve the fully connected movement-cost problem. |
| **H07** | Overlapping/intermediate specialist regions: multiple operations can share intermediate or partially overlapping regions; full exclusivity is not required. | **TESTED — NEGATIVE for distinct specialist overlap; functional intermediate regions NOT_VERIFIED** | `h05_circuit_specialization_v1` (zero learning, verifier PASS 8/8): top-10 hidden-neuron sets for the three outputs overlapped *above* random expectation (median 3.833 vs 1.852) and every hidden neuron had positive mean ablation impact, consistent with broadly shared neurons rather than distinct output specialists; this overlap is distributed causal impact, not evidence of an identified intermediate specialist circuit. No functional intermediate region was verified; Phase 2 prototype rows are parameter tying, not specialist regions. |
| **H08** | Autonomous formation of a computational basis: frequently used operation primitives emerge; number, type, scale unspecified; may be unnamed by known math functions; study definition, generative capacity, independence, equivalence, resource cost. | **HAND-SPECIFIED BASIS ONLY; autonomous formation NOT_VERIFIED** | `h08_h09_basis_composite_v1` (9 fresh runs, verifier PASS 6/6): hand-specified basis `[0.5u?,0.5v?,0.5uv]` trained 3,000 updates (3/3 test pass, median test mean 0.000471); composite target after basis reached 3/3 pass, 0.000683. Basis was specified by the experimenter, not discovered; H08 autonomous basis formation remains NOT_VERIFIED. |
| **H09** | Composite-operation specialist circuits: combine acquired basis functions into new computations and specialize frequently reused composites; computation capability accumulates. | **NARROW TRANSFER SUPPORTED; composite-circuit specialization NOT_VERIFIED** | `h08_h09_basis_composite_v1` (verifier PASS 6/6): PRETRAIN (3,000 basis + 3,000 composite updates) composite test 3/3 pass, median mean NMSE 0.000683 vs SCRATCH-at-3,000 3/3 pass, 0.002757, paired ratio median 0.210 (3/3 <1) ? `H09_BASIS_REUSE_SUPPORTED` narrowly. Basis retention after Stage B collapsed (median test 3.689 vs 0.000471); at equal total 6,000 updates PRETRAIN 0.000683 vs SCRATCH 0.000724 (no net advantage). No composite specialist circuit measured. |
| **H10** | JEPA-type common computational-structure learning: use JEPA/Platonic Representation Hypothesis ideas to discover common operations behind different computational demands; distinguish representation agreement from computation-function agreement. | **NOT_VERIFIED for ARC; source paper checked** | R11 source check (`reports/R11_SOURCE_CHECK_2026_12_16.md`): arXiv:2610.39302 exists, title/authors match, and its theorem relies on ideal finite-world spectral JEPA assumptions (shared positive-pair distribution, injective renderings, population optima, minimizers unique up to rotation, identity predictor not covered for learned predictors). No ARC JEPA experiment or shared-operation discovery test was run. Representation agreement is not evidence of computation-rule agreement. |
| **H11** | Apply ARC to next-token prediction: combine temporal state updates and repeated reuse of specialist circuits; test first on artificial grammar, long-range dependencies, symbol manipulation, variable retention, then natural language; current ARC one-shot input/fixed scalar output needs a separate token-input/vocabulary-output design. | **NOT_VERIFIED** | No token input/vocabulary output design was implemented and no language/grammar experiment was run. All completed ARC-AOS tasks are synthetic fixed-output regression families. |
| **H12** | Tolerate training cost to maximize inference efficiency; recover training search cost through inference reuse; optional conversion of learned splines to low-degree polynomials; long-term targets vs equal-quality Transformer: parameters <=1/10, inference MACs <=1/10, measured inference speed >=3x (targets explicitly not achieved). | **TESTED — NEGATIVE for frozen K1 inference; TARGETS NOT_ACHIEVED** | `h12_inference_cost_v1` (zero learning, verifier v2 PASS 9/9, decision `H12_INFERENCE_COST_NOT_REDUCED`): 280 frozen kernel-v1 checkpoints. On major selected cell N56 nonpolynomial (20 seeds), A2 median CPU 12.716 µs/ex vs A0 8.901 (paired ratio 1.4286, 0/20 cheaper) and A4 7.629 (ratio 1.6667, 0/20); vs equal-quality A1 12.716 (ratio 1.0, 9/20 <1), with A2 storing 3,584 entries vs A1 3,144 and A0 3,136. Test pass: A2/A1 20/20; A0/A4/A3 0/20. Analytic dense MACs per example equal 18,816 for A0–A3 at N56 and 21,600 for A4 at N60. Width scaling CPU slopes ~1.21–1.29. This is a negative result for inference cost of the K1 adaptive implementation on these checkpoints; no Transformer baseline, no spline-to-polynomial conversion, no target achievement. Phase 2 still only gives shape-coefficient/storage reduction (50%/48.4%) without runtime gain. |
| **H13** | KV-cache-free context processing: store past information in a fixed-size recurrent state; memory formula `M_KV = 2 L S D_KV b`, `M_ARC = N b`; Transformer `O(S)` vs ARC `O(1)` for fixed dimensions; example `4.00 GiB` vs `8.0 KiB`; measure memory and inference-time change with context; compare Transformer, Looped Transformer, Mamba, RWKV, prior ARC; preserve long-range dependency, exact retrieval, memory retention, context understanding. | **PARTIAL — arithmetic verified, capability not verified** | `h13_memory_accounting_v1` (verifier PASS 7/7, zero learning): for `L=32, S=32768, D_KV=1024, N=4096, b=2`, KV = 4,294,967,296 bytes = 4.00 GiB, ARC = 8,192 bytes = 8.0 KiB, ratio 524,288x; across `S={1024,4096,32768,131072}`, KV is linear in `S` and ARC state bytes are constant, so conditional `O(S)` vs `O(1)` holds under batch 1, one state vector, equal precision, excluding weights/buffers/vocab/extra memory. **Not verified:** language modeling, long-range dependency, exact retrieval, context understanding, inference-time scaling, baseline comparisons, finite-capacity/finite-precision limits, equal quality. |
| **H14** | Reward-driven autonomous optimization of computation paths: with reward shaping, reduce required width/internal time at equal accuracy. | **NARROW PROXY SUPPORTED; required-width/internal-time reduction NOT_VERIFIED** | `h14_path_optimization_v1` (zero learning, verifier PASS 6/6) re-analyzed 48 frozen H04/H06 checkpoints. MOVE_COST (μ=0.1·mean|W|) preserved 12/12 test pass and reduced causal effective hidden-neuron count from median 8.521 (BASELINE) to **6.707** (paired ratio median 0.830, range 0.152–0.973), top-1 share 0.2551→0.3595; every arm still had all 12 hidden neurons positive-impact and same median first val-pass update 3000. Width 14 and horizon 6 fixed; existing L1-wiring reward re-analyzed, no new path reward, no reduced-width/horizon training. Narrow proxy only; broader H14 remains NOT_VERIFIED. |
| **H15** | Resource-efficiency superiority over Looped Transformer at equal quality on identical hardware. | **MINIMAL PILOTS ONLY; full superiority NOT_VERIFIED** | `h15_looped_tf_pilot_v1` (fresh seeds, N14): ARC 3/3 pass, median 0.0000945, params 308 vs minimal Looped TF D4 0/3, 0.094293, params 241 ? param criterion failed. `h15_scaling_pilot_v1` (fresh seeds, N28): ARC_N28 3/3, median 0.000289, params 1,008 vs LOOPED_TF_N28_D8 3/3, 0.002473, params 849 ? `H15_SCALING_ARC_PARAM_EFFICIENT_NOT_SUPPORTED` (params criterion failed; quality much better for ARC). No tuned baselines/Mamba/RWKV/RNN/language/GPU; no broad superiority claim. |

## 2. R01–R17 research-goal status

| ID | Goal in the source document (summary) | Status | Evidence / gap |
|---|---|---|---|
| **R01** | Explain why simple computations can be hard and complex ones easy; relations among activation, state transition, circuit structure, expressivity, optimization. | **PARTIAL** | Exact minimal-horizon theorem for pure powers with fixed differential readout (`research/analytic_difficulty`), degree-growth and construction proofs (`theory/expressivity.md`), H01 one-step square, Phase 0/1 activation comparisons. No general theory of difficulty ordering or optimization dynamics; finite-budget acquisition is empirical and target-specific. |
| **R02** | Autonomous acquisition of operation elements beyond fixed activations; KAN/splines as a start only; suitable function representation for expressivity, learnability, inference efficiency. | **PARTIAL — implementation-specific** | A0–A4 node-wise anchored compact-cubic spline tests (Phase 0/1/diagnostic/kernel-v1): quality demonstrated in parts, training cost negative for dense spline and only one K1 cell cheaper on acquisition CPU; inference efficiency unmeasured; no other function families tested. |
| **R03** | Autonomous specialist-circuit formation without human-specified type/count; conditions for formation vs non-formation; no explicit router/predefined experts. | **NEGATIVE narrow probe; NOT_VERIFIED** | `h05_circuit_specialization_v1` zero-learning output-specialization probe: 0/12 models met criterion, top-10 overlap above chance (ratio 2.07), no evidence of output-selective specialist neurons in 12 frozen width-56 A2 models. No autonomous formation experiment was run; Phase 2 parameter tying is not circuit formation. |
| **R04** | Aggregate duplicate same-function computations without functional loss; study functional equivalence, redundancy, shareability rather than activation-shape similarity. | **PARTIAL — narrow analogue** | Phase 2 fusion v1 shows post-training tying of 56 activation-shape rows to K=28 prototypes preserves task/retention gates for tested families under joint fine-tune, but all K=28 arms (including uninformed pairing) mostly pass, causal grouping is not necessary/superior, no reward and no direct functional-equivalence/circuit test. |
| **R05** | Operationalize information-movement cost in a fully connected network; compare new-circuit build, duplication, movement, result transport, sharing benefit, contention; when centralize vs decentralize. | **NARROW WIRING PROXY ONLY; full goal NOT_VERIFIED** | `h04_h06_aggregation_cost_v1` tests only mean|W| L1 penalty (dense wiring proxy): `H06_WIRING_PROXY_REDUCED` (12/12 pass, 0.1043 vs 0.2246 median w L1). No build/duplication/movement/transport/contention cost comparison or centralize-vs-decentralize experiment; the source's largest unresolved definition problem remains open. |
| **R06** | Overlapping and intermediate specialist regions; optimal relation between full and partial specialization. | **NEGATIVE narrow probe; NOT_VERIFIED** | `h05_circuit_specialization_v1`: neurons affect outputs broadly with top-10 overlap above random (median intersection 3.833 vs 1.852); no distinct intermediate specialist region identified. No experiment on optimal full vs partial specialization; single-neuron ablation limits apply. |
| **R07** | Autonomous formation of reusable computational basis with unspecified type, count, location, scale; unnamed operations; mathematical definition, generative capacity, independence, equivalence, resource. | **HAND-SPECIFIED BASIS ONLY; autonomous formation NOT_VERIFIED** | `h08_h09_basis_composite_v1` uses a hand-specified quadratic basis and transfers narrowly (H09), but no autonomous discovery of basis type/count/scale, no unnamed primitive, no basis independence/equivalence/resource analysis. |
| **R08** | Hierarchical growth: composites become new specialist circuits recursively; accumulated reusable computation capability. | **NARROW TRANSFER ONLY; hierarchical/specialist growth NOT_VERIFIED** | `h08_h09_basis_composite_v1`: single hand-specified basis-to-composite transfer with 3,000+3,000 updates; severe forgetting of basis and no total-budget advantage; no recursive composite-to-basis or specialist circuit formation. |
| **R09** | Intermittent structural plasticity: exploration, stabilization, fixation, anomaly detection, re-adaptation; decide what/when/how much to reorganize. | **NEGATIVE narrow test; NOT_VERIFIED for autonomous/anomaly-triggered plasticity** | `h03_intermittent_plasticity_v1`: freezing c after 1000 updates gave 10/12 test pass, median NMSE 0.001677 vs 0.000204 ALWAYS (ratio 4.075); periodic scheduled re-adaptation 11/12, median 0.000533; verdict `H03_INTERMITTENT_PLASTICITY_NOT_SUPPORTED`. No learned anomaly detection or autonomous when/what/how-much re-adaptation decision was tested. |
| **R10** | Reward design for computation-system formation, not only correct output; explore reward, loss, optimizer, curriculum, restructuring; architecture expressivity may not be the bottleneck. | **PARTIAL narrow reward evidence; full goal NOT_VERIFIED** | `h04_h06_aggregation_cost_v1` (H04 causal aggregation proxy: 12/12 pass, weighted coeff RMS 0.0129 vs 0.3482; SHAPE control nearly equal) and `h14_path_optimization_v1` (MOVE_COST: 12/12 pass, effective neurons 6.707 vs 8.521, mean|W| 0.1043 vs 0.2246) show two narrow reward-shaping effects on activation-coefficient dispersion and dense wiring/effective-neuron concentration. No autonomous reward discovery/curriculum/restructuring loop, no circuit-level sharing or full computation-system formation; broader R10 remains NOT_VERIFIED. |
| **R11** | Retrieve arXiv:2610.39302, independently inspect content/mathematical premises, and test transfer of JEPA/Platonic Representation Hypothesis to discovering common computational structure; distinguish state agreement from rule agreement. | **SOURCE CHECK DONE; adaptation NOT_VERIFIED** | `reports/R11_SOURCE_CHECK_2026_12_16.md`: paper metadata/title/authors verified; ideal spectral-JEPA theorem assumptions recorded (shared positives, injective rendering, population optima, uniqueness up to rotation, spectral gap, identity predictor caveat). No independent re-proof, no ARC JEPA adaptation, no computation-rule transfer test. |
| **R12** | Cumulative computation capability: reuse existing functions to reduce cost of acquiring new ones; distinguish pretraining/optimization/capacity effects from actual circuit reuse; forgetting, interference, integration, unknown composition. | **NARROW TRANSFER WITH FORGETTING; circuit-level cumulative reuse NOT_VERIFIED** | `h08_h09_basis_composite_v1`: hand-specified basis pretraining reduced composite test error at equal 3,000 Stage-B updates by median ratio 0.210 (3/3 seeds), but basis retention collapsed (3.689 vs 0.000471), no advantage at equal 6,000 total updates (0.000683 vs 0.000724), no circuit-level reuse separation from optimization/capacity effects. Adjacent `research/nonlinear_reuse` remains mixed. |
| **R13** | Separate training and inference cost: allow large training search; fix/compress/simplify learned activations, circuits and paths; treat learning as building/compiling a computer and inference as execution. | **PARTIAL — inference negative on frozen K1; compilation targets open** | `h12_inference_cost_v1` negative: A2 adaptive inference is 1.43x slower CPU than fixed A0 and 1.67x than A4 at the selected cell (0/20 cheaper), equal median CPU to equal-quality A1 (ratio 1.0), with equal dense MACs among A0–A3 at fixed width; no inference-cost reduction shown for the frozen K1 implementation. Phase 2 gives 50% fewer activation-shape coefficients (48.4% metadata bytes, 6.25% total params) with retention after 2,000 joint updates; kernel-v1 acquisition CPU saving is training-time only. No spline-to-polynomial conversion, no compiler/path simplification, no Transformer target achievement. |
| **R14** | Recursive language processing: apply ARC to next-token and latent-state prediction; separate external token time from internal computation steps; reuse mechanism across tokens/contexts; emergent grammar, semantics, memory, reasoning, counting. | **NOT_VERIFIED** | No token I/O design, no language/artificial-grammar experiment. |
| **R15** | KV-cache-free context processing with fixed-size recurrent state; reduce context-length memory while achieving long-range dependency, exact retrieval, memory retention, context understanding; establish information-theoretic limits of fixed-capacity finite-precision state. | **PARTIAL — accounting only** | `h13_memory_accounting_v1` verifies the memory formulas and conditional `O(1)` state vs `O(S)` KV cache. No language model, no long-context capability test, no retrieval/memory experiment, no capacity/information-theoretic bound, no comparisons to Transformer/Looped/Mamba/RWKV. |
| **R16** | Structural advantage of ARC's free recursive computation space vs Transformer, Looped Transformer, RNN, Mamba, RWKV; identify conditions where it is favorable; distinguish block iteration from learned operation-element/specialist/path formation; account for existing models' compute reuse. | **MINIMAL PILOTS ONLY; NOT_VERIFIED** | Two small pilots on polynomial tasks: ARC quality much lower NMSE than minimal Looped TF (N14 0.0000945 vs 0.094293; N28 0.000289 vs 0.002473) but param-efficiency criteria failed (ARC 308>241, 1008>849). No tuned Transformer/or Mamba/RWKV/RNN comparisons, no FLOP matching, no language/GPU; no structural-advantage conclusion. |
| **R17** | Scaling relations among number of computation functions, parameters, state width, internal horizon, specialist count, sharing rate, movement cost; theoretical bounds and measured resource scaling, especially when shareable functions grow. | **DESCRIPTIVE 3-POINT PILOT ONLY; NOT_VERIFIED** | `h15_scaling_pilot_v1`: ARC N14?N28 params ?3.273, analytic dense MAC/ex ?4, median test mean NMSE ?1.161, CPU ?1.218 on one task/3 seeds. No function-count/specialist/sharing-rate/movement-cost scaling, no theoretical sharing limit, no scaling-law conclusion; `theory/scaling.md` conditional formulas do not verify autonomous function-sharing scaling. |

## 3. Final performance targets (source goal document)

| Target vs equal-quality Transformer | Status |
|---|---|
| Parameters <= 1/10 | **NOT_ACHIEVED / NOT_MEASURED.** No equal-quality Transformer comparison. Phase 2's 50% shape-coefficient reduction is 6.25% total W+shape reduction at width 56; far from 1/10 and not a Transformer comparison. |
| Inference MACs <= 1/10 | **NOT_ACHIEVED / NOT_MEASURED.** No MAC accounting or inference benchmark in any completed ARC-AOS study. |
| Measured inference speed >= 3x | **NOT_ACHIEVED / NOT_MEASURED.** No inference speed benchmark. Kernel-v1 CPU ratios are training-acquisition measurements against ARC baselines, not Transformer inference speed. |
| No Transformer-style KV cache | **STRUCTURALLY POSSIBLE; ACCOUNTING VERIFIED; MODEL NOT BUILT.** H13 accounting confirms the formula and conditional `O(1)` persistent-state claim under stated assumptions; no language model or context-capability result exists. |
| Cumulative computation acquisition and reuse | **NOT_VERIFIED.** No experiment demonstrates reuse reducing new-function acquisition cost or actual circuit sharing. |
| Autonomous formation/development of the computation system | **NOT_VERIFIED.** No specialist-circuit, basis, composite or intermittent-plasticity experiment has been completed. |

## 4. What is verified in the repository as of this date

- **Phase 2 fusion v1 (separate preregistration):** full three-stage protocol
  PASS; 744/744 runs `ok`; selected `CAUSAL` 32/32 confirmation and 80/80
  major held-out test successes; verifier v2 PASS 17/17; all failures and
  near-misses preserved; archive 3,106 files / 153,380,197 bytes. Limits:
  single width/K/task suite/CPU backend, parameter/storage accounting only,
  no circuit sharing or causal-grouping superiority.
- **H01 one-step square v1:** zero-learning verification PASS; verifier 7/7;
  fixed one-step pure square impossible on an interval; adaptive one-step
  exact to `5.83e-16`; zero new learning attempts.
- **H13 memory accounting v1:** zero-learning verification PASS; verifier 7/7;
  `4.00 GiB` vs `8.0 KiB`, conditional `O(S)` vs `O(1)` arithmetic verified;
  capability/language claims remain unverified.
- **H12/R13 inference-cost v1:** zero-learning measurement of 280 frozen
  kernel-v1 checkpoints; verifier v2 PASS 9/9; decision
  `H12_INFERENCE_COST_NOT_REDUCED` (A2/A0 CPU ratio 1.4286, A2/A4 1.6667,
  A2/A1 1.0; A2/A1 20/20 test pass vs A0/A4/A3 0/20). Preserved failures:
  `attempt1_error.txt` (missing width map before any result), verifier v1
  fail (`new_learning_attempts` field-location-only). Negative inference
  result for the frozen K1 implementation; no Transformer comparison.
- **H05/H07 circuit-specialization ablation v1:** zero-learning single-neuron
  state ablation in 12 frozen kernel-v1 A2 width-56 models; verifier PASS 8/8;
  verdict `NO_CLEAR_OUTPUT_SPECIALIZATION_9_OF_12_CRITERION_NOT_MET` (0/12
  models, median top-10 overlap 3.833 vs 1.852 random, ratio 2.07; median
  effective neurons 26.29/54; all hidden neurons positive mean impact). Narrow
  negative probe for output-selective specialist neurons; not a refutation of
  all possible circuit specialization.
- **H03/R09 intermittent plasticity v1:** new 36-run training study (fresh data
  seed 2026122700, model seeds 2026122701–2703, width 14, K1 A2, 6000
  updates); verifier PASS 7/7; verdict
  `H03_INTERMITTENT_PLASTICITY_NOT_SUPPORTED` (ALWAYS 12/12 test pass, median
  final mean test NMSE 0.000204; FROZEN 10/12, 0.001677, paired ratio 4.075;
  PERIODIC 11/12, 0.000533). Archive 73 files / 894,149 bytes hashed; new
  learning attempts 36, cumulative ledger 1,280/2,000.
- **H04/H06 aggregation-reward / wiring-proxy v1:** new 48-run training study
  (fresh data seed 2026122800, model seeds 2026122801–2803, width 14, K1 A2,
  6000 updates); verifier PASS 7/7; archive 97 files / 834,333 bytes hashed.
  `H04_CAUSAL_AGGREGATION_SUPPORTED` narrowly (CAUSAL_AGG 12/12 pass, median
  weighted coeff RMS 0.0129 vs BASELINE 0.3482; SHAPE_AGG control 0.0071 but
  11/12 pass); `H06_WIRING_PROXY_REDUCED` narrowly (MOVE_COST 12/12 pass,
  median w L1 0.1043 vs 0.2246). New learning attempts 48, cumulative ledger
  **1,328/2,000** (remaining 672).
- **H14/R10 path-optimization proxy v1:** zero-learning re-analysis of the 48
  frozen H04/H06 checkpoints; verifier PASS 6/6; verdict
  `H14_PATH_OPTIMIZATION_SUPPORTED` narrowly (MOVE_COST median effective
  neurons 6.707 vs BASELINE 8.521, paired ratio median 0.830, test pass
  12/12 vs 12/12; width/horizon fixed, no new reward). Ledger unchanged
  1,328/2,000 (remaining 672).
- **H08/H09 basis-composite transfer v1:** 9 fresh runs (fresh data seed 2026122900, model seeds 2026122901?2903, width 14 K1 A2); verifier PASS 6/6; archive 19 files / 345,769 bytes hashed. `H09_BASIS_REUSE_SUPPORTED` narrowly (PRETRAIN 3/3 pass, median composite test 0.000683 vs SCRATCH-at-3000 0.002757; paired ratio median 0.210, 3/3 <1) but basis retention collapsed to 3.689 vs 0.000471 and equal-total-6000 PRETRAIN 0.000683 vs SCRATCH 0.000724; `H08_AUTONOMOUS_BASIS_NOT_VERIFIED`. New learning attempts 9, cumulative ledger **1,337/2,000** (remaining 663).
- **H15/R16 Looped-Transformer pilot v1:** 6 fresh runs (3 ARC + 3 minimal Looped TF, fresh data seed 2026123000, model seeds 2026123001?3003, width 14, polynomial task, 6000 updates, CPU single thread); verifier v2 PASS 6/6; attempt1 indexing failure preserved as `attempt1_error.txt`, v1 scripts unchanged, v2 runner/verifier used. ARC 3/3 pass, median test mean 0.0000945, params 308, MAC/ex 1,176, CPU 3.281 s; TF 0/3, median 0.094293, params 241, MAC/ex 17,820, CPU 40.047 s. Verdict `H15_PILOT_ARC_PARAM_EFFICIENT_NOT_SUPPORTED` (ARC params 308 > TF 241). Archive 13 files / 227,301 bytes hashed; learning attempts 6, ledger **1,343/2,000** (remaining 657).
- **H15/R16/R17 scaling pilot v1:** 9 fresh runs (data seed 2026123100, model seeds 2026123101?3103, polynomial task, horizon 6, 6000 updates, CPU single thread; ARC_N14, ARC_N28, LOOPED_TF_N28_D8); verifier PASS 6/6; archive 19 files / 268,570 bytes hashed. All 3/3 test pass; medians: ARC_N14 0.0002487 (308 params, MAC 1,176, CPU 3.297 s), ARC_N28 0.0002888 (1,008 params, MAC 4,704, CPU 4.016 s), LOOPED_TF_N28_D8 0.0024726 (849 params, MAC 141,144, CPU 52.922 s). Verdict `H15_SCALING_ARC_PARAM_EFFICIENT_NOT_SUPPORTED` (ARC params 1008>849). New learning attempts 9, cumulative ledger **1,352/2,000** (remaining 648).
- **R11 source check:** arXiv:2610.39302 metadata and ideal-theorem
  assumptions checked; no independent re-proof and no ARC JEPA experiment.
- **Prior studies retained unchanged:** Phase 0 PASS 49 checks; Phase 1 v1
  exploration FAIL (0/12 eligible); diagnostic v1 `FUNCTION_EVALUATION_DOMINATED`;
  kernel v1 PASS (implementation/cell-specific).
- **All-work verification:** script `src/verify_all_work.py` verifies frozen
  manifests, all external archive hashes, prior verifier records, ledger
  arithmetic, JSON parsing and document links; see
  `reports/ALL_WORK_VERIFICATION.md` for the latest PASS count.
- **Learning ledger:** 180 (Phase 1 v1) + 320 (kernel v1) + 744 (Phase 2 v1) +
  36 (H03 plasticity v1) + 48 (H04/H06 v1) + 9 (H08/H09 v1) + 6 (H15 pilot v1) + 9 (H15 scaling v1) = **1,352 / 2,000**; diagnostic 0;
  H01 0; H13 0; H12 0; H05 0; H14 0. Remaining budget **648**.

## 5. Research priority mapping and next honest steps

The source priority list (H01/H02 first, then H12, then H04–H07, H03, H08–H10,
H11) and the source "central hypothesis" (accumulate acquired computational
functions as reusable capital to reduce future computation resources) remain
research directions, not verified results.

1. **H12 / R13 inference-cost study (priority 2) — DONE, NEGATIVE:**
   `h12_inference_cost_v1` measured 280 frozen kernel-v1 checkpoints and
   returned `H12_INFERENCE_COST_NOT_REDUCED` (A2 slower than fixed A0/A4;
   no CPU advantage vs equal-quality A1; equal dense MACs at same width;
   A0/A4/A3 fail quality 0/20). Any spline-to-polynomial conversion or
   compression that aims at inference cost must be a new separately
   preregistered version with equivalence error bounds and quality checks;
   do not reinterpret this negative result as success. The next unresolved
   high-priority area from the source list is H04–H07/R03–R06 (functional
   aggregation and circuit sharing).
2. **H04–H07 / R03–R06 structural-reward and circuit-sharing studies:** need
   an operational definition of functional equivalence/movement cost in dense
   `W` and a new separately preregistered training study; cannot be inferred
   from Phase 2 tying.
3. **H03/H08/H09/H10/H11/H14/H15 and R07–R12/R14/R16/R17:** require new
   tournament/analysis designs; no positive claim is made now.
4. Any new experiment must be a **new separately preregistered version** with
   frozen plan/config/fresh seeds/bounded run counter <=756 remaining attempts
   and an independent verifier; never edit frozen manifests or relax existing
   gates; preserve all failures and censored outcomes.
