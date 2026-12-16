# R12 circuit-level cumulative reuse v2: neuron-impact overlap in partial-sharing checkpoints

Status: **COMPLETE — `R12_CIRCUIT_REUSE_V2_SUPPORTED` (narrow/saturated-proxy only; 0 new learning attempts); independent verifier v3 PASS 5/5.** Ledger remains **1,919/2,000** (remaining 81).

Zero-new-learning prospective re-analysis of the 18 frozen checkpoints of `h06_partial_sharing_v2` (3 seeds × groups DEDICATED_A/B paired as DEDICATED_PAIR, FULL_SHARED, PARTIAL_R1/R2/R4; width14 K1 A2 horizon6, active times[1,3,5], validation512, task-channel input). Source external archive `~/ARC_Library/ARC_AOS_h06_partial_sharing_v2` (37 files) and source dataset/checkpoint hashes were rechecked.

Method: for each group/seed and each task A/B, reconstruct effective `W_t` (`PARTIAL`: `W0+U_tV_t`; FULL: `W0`; dedicated pair: separate A/B checkpoints). Compute baseline validation mean active NMSE; then for each hidden neuron0..11 set that neuron to0 after every update and compute ablated NMSE. Impact = ablated − baseline; normalize positive impacts to probability profile. Metrics: profile overlap `sum_j min(pA_j,pB_j)`, top4 Jaccard (ties by lower index), shared significant neurons at threshold 0.01 of positive impact sum, effective neurons (entropy), baseline NMSE.

## Results (medians over 3 seeds)

| Group | Median profile overlap | Median top4 Jaccard | Median shared neurons (/12) | Median baseline NMSE A | B | Source task pass |
|---|---:|---:|---:|---:|---:|---:|
| DEDICATED_PAIR (control) | 0.6709 | 0.3333 | 12.0 | 0.0004750 | 0.0004608 | 6/6 |
| FULL_SHARED | 0.7687 | **0.6000** | 12.0 | 0.0019155 | 0.0016961 | 6/6 |
| PARTIAL_R1 | 0.7606 | 0.3333 | 12.0 | 0.0007102 | 0.0012663 | 6/6 |
| **PARTIAL_R2 (primary)** | **0.7916** | 0.3333 | 12.0 | 0.0003862 | 0.0006260 | 6/6 |
| PARTIAL_R4 | 0.7901 | 0.3333 | 12.0 | 0.0003006 | 0.0005375 | 6/6 |

- Frozen primary criteria for PARTIAL_R2 vs DEDICATED_PAIR: `overlap_improved` **true** (0.7916 > 0.6709, and per-seed R2 > dedicated in all3 seeds: 0.7916>0.6709, 0.8141>0.6413, 0.7627>0.7323); `shared_neurons_not_lower` **true** (12≥12); `source_task_quality_preserved` **true** (6/6=6/6). All three → `R12_CIRCUIT_REUSE_V2_SUPPORTED`.
- **Important proxy caveat:** shared-neuron threshold0.01 is saturated (12/12 in nearly every run; FULL_SHARED seed6603 11), so `shared_neurons_not_lower` is uninformative/equality only; top4 Jaccard for PARTIAL_R2 equals dedicated median0.3333 (no top4 improvement), while FULL_SHARED reaches0.6 but failed H06 quality/resource criteria. Thus evidence is limited to higher continuous profile overlap, not top-set identity, circuit equivalence, cumulative multi-stage capability or cost savings.
- R2 and R4 show similarly high overlap (~0.79); R1 ~0.76; shared variants all above dedicated0.6709. Dedicated pair is an index-matched control from separate trained models sharing initialization coordinates, so initialization/coordinate-ordering effects cannot be fully excluded.
- **Preserved verifier failures:** v1 crashed on `set(cfg['groups'] | {...})` list/set TypeError (`attempt1_verify_error.txt`); v2 fixed type but failed group-set comparison because config label DEDICATED_PAIR maps to source records DEDICATED_A/B (`attempt2_verify_error.txt`, wrote failed 3/5 verification). Frozen scripts/analysis unchanged; `r12c2_verify_v3.py` fixed expected source group mapping and passed 5/5.

## Verification and limits

Independent verifier `r12c2_verify_v3.py`: **PASS 5/5** (`verification.json`): 7 local manifest text hashes + source archive manifest raw hash + all37 source archive files rehashed; 18 source records grid/status; replay of all per-seed ablation metrics on all18 checkpoints max diff0; criteria/verdict/ledger(0 new, cumulative1,919/2,000) recomputed. Limits: zero new learning; one width14 two-task H06 archive, 3 seeds, validation512 neuron-index ablation proxies; dedicated control cannot exclude coordinate-order effects; saturating shared-neuron count; no circuit equivalence, cumulative capability/cost, biological or broad R12/H08/H09/final-target claim.
