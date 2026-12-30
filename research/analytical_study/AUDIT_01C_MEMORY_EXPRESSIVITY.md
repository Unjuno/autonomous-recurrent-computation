# AUDIT-01C: Memory, synchronization and expressivity
Pinned source 977c27765ec6f94ae2ee1818e527d6f4f627fb50. Retrieved theorem sections of all 18 documents IV–VI. Same-assistant review, not independent certification.
| ID | Main claim review |
|---|---|
| IV-01 | Real vs finite precision capacity, packing and binary fixed points consistent. |
| IV-02 | Exponential and critical polynomial forgetting, threshold lifetime consistent. |
| IV-03 | Neutral pair and binary invariant intervals consistent. |
| IV-04 | Scheduled accumulator and overwrite consistent with supplied commands and duplicated initial old value. |
| IV-05 | Paired cross-talk and robust binary coupling consistent. |
| IV-06 | Uniform grid and repetition bounds consistent; no actual hardware equivalence. |
| V-01 | Cyclic register, Burnside count and phase caveats consistent. |
| V-02 | Local orbit persistence and tube certificates consistent. |
| V-03 | Rotation and phase observation bounds consistent. |
| V-04 | Vandermonde and orthogonal frequency recovery consistent; clarify initial port transient. |
| V-05 | Rotating consensus and directed locking consistent. |
| V-06 | Selective synchronization and private memory consistent. |
| VI-01 | Piecewise rational and scaled polynomial compilation consistent. |
| VI-02 | Algebraic dependence and generic rank consistent; prior repository theorem claims not independently audited. |
| VI-03 | Uniform closure proof consistent conditional on Stone-Weierstrass and semialgebraic dimension theorem; explicitly exclude zero evaluation point. |
| VI-04 | Arithmetic selector and Boolean construction consistent. |
| VI-05 | Macrocycle compiler consistent; clarify counter dimension notation. |
| VI-06 | Degree and lowest-degree bound, counting and layered width upper bound consistent; no optimality claim. |
Corrections: [{"p":"V_cycle_phase_synchronization/V_04_period_phase_multiplexing.md","commit":"e04a79689535f472e3b707c8f7ea0cf83d00403a","match":true},{"p":"VI_computational_expressivity/VI_03_universal_approximation.md","commit":"27029952cf2fef8593c44157164b1470c90266e3","match":true},{"p":"VI_computational_expressivity/VI_05_sequential_algorithms.md","commit":"7e465feb0c004d3a865d321a6c7e2058b2dd7174","match":true}]
Binary64 uniform endpoint grid test, b=5,6,7,8, exact scalar activation evaluated numerically then nearest grid rounding: 300 eligible grid points, 0 interval violations. This checks clean scalar quantization only, not arbitrary additive errors or hardware. Analytic certificate margin 3/56; no claim minimal b. No archived script, training, external theorem source audit, or independent review. Architecture unchanged. Next AUDIT-01D VII–IX.
