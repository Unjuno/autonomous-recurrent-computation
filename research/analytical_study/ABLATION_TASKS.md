# ARC ablation execution backlog

Status: all 17 structural ablations from XII-06 now have paired-seed5 pilot receipts in `research/arc_ablations_v1/README.md` (first batch AB-01,02,04,05,06,08,09,10,15,17 verifier13/13; second batch AB-03,07,11,12,13,14,16 verifier24/24; AB-12/13/16 dedicated tasks, AB-17 hold-output termination). Confirmatory multi-task/multi-theory audits, language-scale confirmations, SC and LP tasks still queued. Priority is a design judgment, not measured superiority; negative/mixed results preserved.

Preserve Original ARC and existing results. Audit corresponding analytical proofs before using them. Use paired seeds (pilot >=5, confirmatory sample size from pilot variance and predeclared effect), fixed train/validation/test splits, matched information and separately matched parameter/MAC budgets, identical optimizer protocol where appropriate. Record commit, config, seeds, dtype, hardware, clock, batch, raw metrics, uncertainty and failures. Freeze thresholds before confirmatory runs; report PASS/FAIL/UNCERTAIN separately for hypotheses and execution. No paid resources without approval. Do not claim experiments ran unless receipts exist.

- [x] AB-01 (P1) **Activation** — ARC vs tanh/ReLU and central quadratic variants; arithmetic acquisition, saturation, stability. (pilot receipt: `research/arc_ablations_v1/README.md`, 5 paired seeds)
- [x] AB-02 (P1) **Weight sharing** — Tied vs untied; matched MAC and separately matched parameters; causal reuse. (pilot receipt above)
- [x] AB-03 (P2) **Symmetry** — Symmetric vs asymmetric; cycle and transient gain. (pilot receipt above: symmetric fails0/5, transient gain1.00 vs1.94 negative)
- [x] AB-04 (P2) **Self connections** — Diagonal allowed vs zero; memory lifetime. (pilot receipt above)
- [x] AB-05 (P1) **Width** — Width sweep; retrieval capacity and loss. (pilot receipt above; plus language-scale width studies in research/)
- [x] AB-06 (P1) **Horizon** — Horizon sweep; extrapolation and gradient norms. (pilot receipt above; extrapolation pending)
- [x] AB-07 (P2) **Bias** — Zero vs learned bias vs constant initial coordinate. (pilot receipt above: both pass5/5 but no mean gain, 1/5 and2/5 wins)
- [x] AB-08 (P0) **Readout** — Fixed vs learned vs multiple fixed ports; output observability. (pilot receipt above)
- [x] AB-09 (P1) **Input reinjection** — Initial-only vs streaming, explicitly separate information interfaces. (pilot receipt above)
- [x] AB-10 (P1) **Matrix count** — K=1,2,3,4 periodic; matched budgets and phase compilation. (pilot receipt above; exact phase compilation proof in XII-06)
- [x] AB-11 (P2) **Gates** — Explicit vs implicit memory control; acquisition and retention. (pilot receipt above: explicit per-unit gate passes5/5 threshold but ~9x worse error,0/5 wins negative)
- [x] AB-12 (P2) **Fast weights** — Additive vs delta vs implicit ARC; interference and overwrite. (dedicated receipt above: delta dominates overwrite0.348 vs2.938; unique/interference MSE-vs-sign split; implicit streaming ARC near chance negative)
- [x] AB-13 (P2) **Sparsity** — Dense vs structured masks vs post-training pruning; causal preservation and measured speed. (receipt above: unstructured prune fails0/5 even25%; block32 passes5/5/block16 4/5 but structured blocks are slower than dense at width64; no speed win)
- [x] AB-14 (P2) **Rank** — Exact factorization vs imposed rank; loss and MAC. (pilot receipt above: no robust rank improvement; rank48 mixed3/5 at1.5x budget, matched rank32 worse, rank8/16 0/5 wins)
- [x] AB-15 (P0) **Reward timing** — Terminal vs intermediate vs curriculum; gradient interference and acquisition. (pilot receipt above)
- [x] AB-16 (P2) **Precision** — FP64/32 reference, FP16/BF16/INT8; state vs weights vs accumulator. (receipt above: FP64/FP32/BF16 training pass5/5, FP16 training destabilizes0/5; all13 inference modes pass5/5 with FP16 near-lossless and INT8 worst ~6.9x)
- [x] AB-17 (P0) **Adaptive termination** — Fixed horizon vs external observer vs learned halt; false stop, missed stop, latency. (pilot receipt above, hold-output task)

## Cross-cutting acceptance
Teacher feasibility vs random-init acquisition; causal intervention with matched controls; held-out composition and time extrapolation; robust memory under perturbations; actual runtime and energy where available. Audit all 72 documents, archive reproducible scripts and fix errors before relying on claims. Do not replace Original ARC; implement variants separately. Main receives verified artifacts only. Core hypothesis: preserve fixed W and activation, improve training, output extraction/termination, trajectory-specific stability and structure-aware execution first. No blanket contraction constraint; it can erase memory. Online reinjection is a separate interface extension. No automatic claim of empirical superiority.

## P0 priority extension: sequential context formation

- [ ] SC-00 and SC-AB01–10: [Sequential context research and execution plan](SEQUENTIAL_CONTEXT_RESEARCH.md). Execute inventory and prefix correctness first, then matched-budget experiments. Preserve all AB-01–17. This extension takes priority over unrelated P1/P2 tasks.


## Learning potential (LP-01–15) execution entry point
- [ ] LP-AB68–72 (P0): integrated dense acquisition, causal identification, retention/reuse, matched-budget algorithm comparison, replication. See [LP-15](learning_potential/LP_15_autonomous_function_formation.md).
- [ ] LP-AB01–67: execute detailed protocols in the LP-01–14 documents under [learning_potential](learning_potential/). Prioritize feasibility vs dense acquisition, finite-budget depth curriculum failure, and matched-budget RL comparisons. Audit proofs and task IDs before execution; no claim of completed experiments. Preserve Original; derived variants separate. Record all failures and raw results.
