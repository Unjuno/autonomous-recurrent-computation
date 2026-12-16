# H06/R05 circuit-sharing and strong movement-cost learning intervention v1

Status: **COMPLETE — `H06_LOWRANK_SHARING_NOT_SUPPORTED`, `H06_STRONG_MOVE_COST_NOT_SUPPORTED`; verifier PASS 6/6.** New learning attempts **18**; ledger **1,568/2000** (remaining 432).

Fresh data seed 2026125200, model seeds 2026125201–5203, width14 K1 A2 horizon6, 6000 updates, batch32, Adam lr0.001, CPU single thread; 3 arms × 2 tasks (polynomial, nonpolynomial) × 3 seeds =18 runs all `ok`. Arms: DENSE_BASELINE (dense W14×14, task loss); SHARED_LOWRANK_R7 (W=U14×7·V7×14 rank≤7, same308 params/MAC1,176 as baseline, truncated-SVD init); MOVE_COST_MU05 (dense W + 0.5·mean|W| reward).

| Arm | Val/Test pass | Median test NMSE | mean|W| | Eff. rank W | Eff. neurons | Eff. temporal paths | Output overlap | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DENSE_BASELINE | 6/6 | 0.0008716 | 0.22746 | 11.456 | 9.079 | 3.8980 | 0.4701 | 3.406 |
| SHARED_LOWRANK_R7 | 5/6 | 0.0021107 | 0.21148 | **5.610** | **8.536** | 3.9770 | 0.5071 | 3.438 |
| MOVE_COST_MU05 | 3/6 | 0.0025091 | **0.05451** | 5.709 | **6.097** | 4.0641 | 0.4926 | 3.313 |

- Low-rank sharing criteria: quality preserved FALSE (5<6 pass; median 0.002111 > 1.25×0.0008716+1e-4=0.001190); effective rank lower TRUE (5.610<11.456); effective neurons <= baseline TRUE (8.536≤9.079) → NOT_SUPPORTED.
- Strong move-cost criteria: pass>=baseline FALSE (3<6; nonpolynomial 0/3); wire mass lower TRUE (0.0545<0.2275); effective neurons lower TRUE (6.097<9.079); effective temporal paths lower FALSE (4.064>3.898) → NOT_SUPPORTED.
- Fidelity note: LOWRANK R7 created a real rank7 W_eff with lower effective rank and slightly lower neuron usage, and μ=0.5 strongly reduced wiring mass/neurons, but both failed quality/complete-criterion requirements; W_eff still executed dense at inference (no speed claim).
- Verifier PASS 6/6 (8 pre-run hashes + dataset SHA `e6f2d776…`, 37-file archive/416,257 bytes, 18 runs, quality/diagnostics replay max diff 0 including U@V=w check, summary/verdict/ledger recomputed). Limits: width14 K1 A2, two synthetic tasks, 3 seeds, one rank7 and one μ=0.5 setting, CPU only; proxies not full circuit sharing/movement-cost economics; broad H06/R05, H04/H14/R12 and final targets NOT_VERIFIED.
