# R12 circuit-level cumulative reuse v2: neuron-impact overlap in partial-sharing checkpoints — result report

Date: 2026-12-17 (Asia/Tokyo). Prereg: `../preregistration/R12_CIRCUIT_REUSE_V2.md`; experiment: `../experiments/r12_circuit_reuse_v2/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `R12_CIRCUIT_REUSE_V2_SUPPORTED` (narrow/saturated-proxy only); independent verifier v3 PASS 5/5; new learning attempts **0**; ledger unchanged **1,919/2,000** (remaining 81).

Zero-new-learning re-analysis of 18 frozen `h06_partial_sharing_v2` checkpoints (3 seeds × DEDICATED_A/B mapped to DEDICATED_PAIR, FULL_SHARED, PARTIAL_R1/R2/R4; width14 K1 A2 horizon6, active[1,3,5], validation512, task-channel input). Source archive `~/ARC_Library/ARC_AOS_h06_partial_sharing_v2` 37 files all rehashed. For each task A/B reconstruct effective weights (`PARTIAL`: `W0+U_tV_t`; FULL: `W0`; dedicated pair: separate checkpoints), compute baseline validation mean NMSE and ablated NMSE with each hidden neuron0..11 zeroed after every step; impact=ablated−baseline; positive profile normalized. Overlap=`sum_j min(pA_j,pB_j)`, top4 Jaccard, significant shared neurons at 0.01 of positive impact sum.

## Results (medians over 3 seeds)

| Group | Profile overlap | Top4 Jaccard | Shared neurons/12 | Baseline NMSE A | B | Source pass |
|---|---:|---:|---:|---:|---:|---:|
| DEDICATED_PAIR | 0.6709 | 0.3333 | 12.0 | 0.0004750 | 0.0004608 | 6/6 |
| FULL_SHARED | 0.7687 | **0.6000** | 12.0 | 0.0019155 | 0.0016961 | 6/6 |
| PARTIAL_R1 | 0.7606 | 0.3333 | 12.0 | 0.0007102 | 0.0012663 | 6/6 |
| PARTIAL_R2 (primary) | **0.7916** | 0.3333 | 12.0 | 0.0003862 | 0.0006260 | 6/6 |
| PARTIAL_R4 | 0.7901 | 0.3333 | 12.0 | 0.0003006 | 0.0005375 | 6/6 |

- Frozen criteria PARTIAL_R2 vs DEDICATED_PAIR: overlap improved true (0.7916>0.6709; all3 per-seed R2>dedicated: .7916>.6709, .8141>.6413, .7627>.7323); shared neurons not lower true (12≥12); source task quality preserved true (6/6=6/6) → `R12_CIRCUIT_REUSE_V2_SUPPORTED`.
- **Critical caveat:** shared-neuron count at threshold0.01 saturates at12/12 in nearly all runs (FULL_SHARED seed6603=11), so that criterion is equality-only/uninformative. Top4 Jaccard for R2 median0.3333 equals dedicated0.3333 (no improvement in top-set identity); FULL_SHARED reaches0.6 but failed H06 quality/resource criteria. Thus narrow evidence is continuous profile overlap only, not top-neuron identity, circuit equivalence, cumulative multi-stage capability or cost savings.
- R2/R4 overlap ~0.79, R1 ~0.76, all shared variants > dedicated0.6709. Dedicated control is two separate trained models with shared seed coordinate initialization; coordinate/initialization effects remain possible.
- **Preserved verifier failures:** `attempt1_verify_error.txt` records v1 list|set TypeError; v2 fixed type but failed group-set mapping (config DEDICATED_PAIR vs source DEDICATED_A/B) and wrote failed3/5 output, recorded in `attempt2_verify_error.txt`. Frozen v1/v2 and analysis unchanged; `r12c2_verify_v3.py` fixed expected group mapping and passed5/5.

## Verification and artifacts

- Independent verifier `src/r12c2_verify_v3.py`: **PASS 5/5** (`experiments/r12_circuit_reuse_v2/verification.json`): 7 manifest file hashes + source archive manifest hash + all37 source files; 18 source records/groups/status; replay all per-seed ablation metrics was max abs diff0; criteria/verdict/ledger0 new/cumulative1,919/2,000 recomputed.
- Code/config: `src/r12c2_freeze.py`, `src/r12c2_analyze.py`, `src/r12c2_verify.py`, `src/r12c2_verify_v2.py`, `src/r12c2_verify_v3.py`, config `configs/r12_circuit_reuse_v2.json`, prereg `preregistration/R12_CIRCUIT_REUSE_V2.md`, experiment `experiments/r12_circuit_reuse_v2/` (`result.json`, `r12c2_manifest.json`, `verification.json`, failure logs, README), report `reports/R12_CIRCUIT_REUSE_V2.md`.
- Limits: zero new learning; one width14 two-task archive, 3 seeds, validation512 neuron-index ablation proxies; saturating shared-neuron criterion; index-matched dedicated control cannot exclude initialization/coordinate-order effects; no circuit equivalence, cumulative capability/cost, biological or broad R12/H08/H09/final-target verification.
