# ARC ablation execution backlog

Status: first paired-seed pilot batch executed in `research/arc_ablations_v1/README.md` for AB-01,02,04,05,06,08,09,10,15,17 on one synthetic task (receipts + verifier 13/13); remaining tasks and confirmatory multi-task audits still queued. All 17 structural ablations from XII-06. P0 first, P1 next, P2 thereafter; priority is a design judgment, not measured superiority.

Preserve Original ARC and existing results. Audit corresponding analytical proofs before using them. Use paired seeds (pilot >=5, confirmatory sample size from pilot variance and predeclared effect), fixed train/validation/test splits, matched information and separately matched parameter/MAC budgets, identical optimizer protocol where appropriate. Record commit, config, seeds, dtype, hardware, clock, batch, raw metrics, uncertainty and failures. Freeze thresholds before confirmatory runs; report PASS/FAIL/UNCERTAIN separately for hypotheses and execution. No paid resources without approval. Do not claim experiments ran unless receipts exist.

- [x] AB-01 (P1) **Activation** — ARC vs tanh/ReLU and central quadratic variants; arithmetic acquisition, saturation, stability. (pilot receipt: `research/arc_ablations_v1/README.md`, 5 paired seeds)
- [x] AB-02 (P1) **Weight sharing** — Tied vs untied; matched MAC and separately matched parameters; causal reuse. (pilot receipt above)
- [ ] AB-03 (P2) **Symmetry** — Symmetric vs asymmetric; cycle and transient gain.
- [x] AB-04 (P2) **Self connections** — Diagonal allowed vs zero; memory lifetime. (pilot receipt above)
- [x] AB-05 (P1) **Width** — Width sweep; retrieval capacity and loss. (pilot receipt above; plus language-scale width studies in research/)
- [x] AB-06 (P1) **Horizon** — Horizon sweep; extrapolation and gradient norms. (pilot receipt above; extrapolation pending)
- [ ] AB-07 (P2) **Bias** — Zero vs learned bias vs constant initial coordinate.
- [x] AB-08 (P0) **Readout** — Fixed vs learned vs multiple fixed ports; output observability. (pilot receipt above)
- [x] AB-09 (P1) **Input reinjection** — Initial-only vs streaming, explicitly separate information interfaces. (pilot receipt above)
- [x] AB-10 (P1) **Matrix count** — K=1,2,3,4 periodic; matched budgets and phase compilation. (pilot receipt above; exact phase compilation proof in XII-06)
- [ ] AB-11 (P2) **Gates** — Explicit vs implicit memory control; acquisition and retention.
- [ ] AB-12 (P2) **Fast weights** — Additive vs delta vs implicit ARC; interference and overwrite.
- [ ] AB-13 (P2) **Sparsity** — Dense vs structured masks vs post-training pruning; causal preservation and measured speed.
- [ ] AB-14 (P2) **Rank** — Exact factorization vs imposed rank; loss and MAC.
- [x] AB-15 (P0) **Reward timing** — Terminal vs intermediate vs curriculum; gradient interference and acquisition. (pilot receipt above)
- [ ] AB-16 (P2) **Precision** — FP64/32 reference, FP16/BF16/INT8; state vs weights vs accumulator.
- [x] AB-17 (P0) **Adaptive termination** — Fixed horizon vs external observer vs learned halt; false stop, missed stop, latency. (pilot receipt above, hold-output task)

## Cross-cutting acceptance
Teacher feasibility vs random-init acquisition; causal intervention with matched controls; held-out composition and time extrapolation; robust memory under perturbations; actual runtime and energy where available. Audit all 72 documents, archive reproducible scripts and fix errors before relying on claims. Do not replace Original ARC; implement variants separately. Main receives verified artifacts only. Core hypothesis: preserve fixed W and activation, improve training, output extraction/termination, trajectory-specific stability and structure-aware execution first. No blanket contraction constraint; it can erase memory. Online reinjection is a separate interface extension. No automatic claim of empirical superiority.

## P0 priority extension: sequential context formation

- [ ] SC-00 and SC-AB01–10: [Sequential context research and execution plan](SEQUENTIAL_CONTEXT_RESEARCH.md). Execute inventory and prefix correctness first, then matched-budget experiments. Preserve all AB-01–17. This extension takes priority over unrelated P1/P2 tasks.


## Learning potential (LP-01–15) execution entry point
- [ ] LP-AB68–72 (P0): integrated dense acquisition, causal identification, retention/reuse, matched-budget algorithm comparison, replication. See [LP-15](learning_potential/LP_15_autonomous_function_formation.md).
- [ ] LP-AB01–67: execute detailed protocols in the LP-01–14 documents under [learning_potential](learning_potential/). Prioritize feasibility vs dense acquisition, finite-budget depth curriculum failure, and matched-budget RL comparisons. Audit proofs and task IDs before execution; no claim of completed experiments. Preserve Original; derived variants separate. Record all failures and raw results.
