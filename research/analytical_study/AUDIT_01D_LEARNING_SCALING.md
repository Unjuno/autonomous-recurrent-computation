# AUDIT-01D: Functional formation, learning and scaling
Pinned source 99d806f21f71c7fa75841446a107ce8367819410. Reviewed main theorem sections of 18 documents. Same assistant, not independent certification.
| ID | Review |
|---|---|
| VII-01 | Local causal projection and fiber closure consistent; decodability not causality. |
| VII-02 | Coordinate closure and transverse bounds consistent; clarify row difference notation. |
| VII-03 | Coupling comparison and product composition consistent. |
| VII-04 | Cross-time fiber criterion and queue reuse consistent; no external streaming. |
| VII-05 | Hierarchical product and error propagation consistent. |
| VII-06 | Switching compiler checked algebraically; logical masking not compute skipping. |
| VIII-01 | Exact-fit Hessian and origin degeneracy consistent. |
| VIII-02 | Shared BPTT and norm bounds consistent. |
| VIII-03 | Neutral memory state vs parameter sensitivity consistent. |
| VIII-04 | Gram and convex hull descent consistent. |
| VIII-05 | Auxiliary timing and incompatible restricted targets consistent. |
| VIII-06 | Escape lower bound and local PL conditional on staying in region. |
| IX-01 | Weighted cycle Hankel witness and quadratic width bound consistent. |
| IX-02 | Fixed-weight nonmonotonicity and cost-aware stopping consistent. |
| IX-03 | Cayley-Hamilton history separation and cyclic compilation consistent. |
| IX-04 | Integer proxy optimum and rank cost consistent. |
| IX-05 | MAC accounting and conditional data allocation consistent. |
| IX-06 | Statistical/output floors and conditional cost optimum consistent. |
Correction receipts: [{"p":"VII_autonomous_function_formation/VII_02_subcircuit_formation_conditions.md","commit":"f023cdac3361006fa8aa42cd9b2080aadc96ed91","match":true}]
Additional check: 100 central finite differences of closed-form neutral-pair output sqrt(2)*s*alpha^T at alpha=1, step 1e-5, T=1,2,4,8,16, s=(i-10.5)/25, i=1..20. Max absolute derivative discrepancy 3.010775984080283e-8; tolerance 1e-6. This is closed-form arithmetic, not independent dense BPTT. Prior external theorem claims not independently audited. No training, archived script, or architecture changes. Next AUDIT-01E.

## Recovery verification
Following an interrupted API operation, main was reread. VII-05 includes k>=1 and the two-leaf minimum (blob c73a9dbd6a0df2532f339fc8d164c52da54eab5e). IX-03 open input domain clarification committed f342762e9e9e6281395b8fca45d03018deea2e0f, exact readback verified. Existing report preserved. Main-claim review complete for 18 IDs; secondary claims and independent reproducibility remain pending.
