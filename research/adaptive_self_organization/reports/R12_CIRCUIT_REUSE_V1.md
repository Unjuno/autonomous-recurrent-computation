# R12 circuit-level cumulative-reuse intervention v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/R12_CIRCUIT_REUSE_V1.md`; experiment: `../experiments/r12_circuit_reuse_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `R12_CIRCUIT_REUSE_SUPPORTED` (narrow proxy); verifier PASS 5/5; new learning attempts 0; ledger 1,568/2000 (remaining 432).

## Inputs / operations
All 9 frozen checkpoints/records from `h08_h09_basis_composite_v1` (external archive `~/ARC_Library/ARC_AOS_h08_h09_v1`; 3 seeds) and source dataset; all hashes verified. Validation512, width14 K1 A2 horizon6, hidden0..11/readout12,13. For each seed: Stage-A basis checkpoint yields per-neuron state-ablation impacts `m_A` on basis validation; `S_A`=top4 neurons, `L_A`=bottom4, normalized profile `q_A`. At Stage-B composite validation for `stageB_pretrain` (StageB 3000 updates), `stageB_scratch` snapshot `w_3000,c_3000` (equal StageB 3000 updates), and scratch final 6000 descriptive, measured set-ablation impact for `S_A`/`L_A`, `specificity=impact_S_A−impact_L_A`, profile overlap `sum min(q_A,q_B)`, top4 Jaccard `|S_A∩S_B|/|union|`.

## Medians by checkpoint

| Checkpoint | Composite base NMSE | impact top4 | impact bottom4 | specificity | profile overlap | top4 Jaccard |
|---|---:|---:|---:|---:|---:|---:|
| stageB_pretrain (3000) | 0.0007019 | 1.7658 | 1.4727 | -0.01743 | **0.7491** | 0.3333 |
| stageB_scratch @3000 | 0.0029128 | 2.2273 | 1.3604 | -0.20953 | 0.6563 | 0.3333 |
| stageB_scratch @6000 | 0.0007081 | 2.3582 | 1.4145 | -0.25360 | 0.6901 | 0.3333 |

Paired deltas (pretrain − scratch@3000): specificity `[0.001775, 2.76319, 2.57206]` median 2.57206 (3/3 >0); profile overlap `[0.050102, 0.117848, 0.117734]` median 0.11773 (3/3 >0); top4 Jaccard `[0.0, 0.266667, 0.190476]` median 0.19048 (2/3 >0). Test pass counts: pretrain final 3/3, scratch captured-at-3000 3/3, scratch final6000 3/3 → criterion 1 true; all median/≥2-of-3 delta criteria true → **`R12_CIRCUIT_REUSE_SUPPORTED`**.

- **Nuance/limits:** all criteria are relative to scratch@3000; absolute top4 Jaccard median is 0.333 in every checkpoint (chance-level 4/12 overlap) and specificity is negative for both pretrain and scratch (ablating Stage-A bottom4 hurts composite slightly more than top4 on median), so absolute neuron-role persistence is weak. Evidence supports only relative Stage-A-important neuron profile persistence/paired specificity advantage under pretraining vs equal-update scratch in this setting; it does not prove function/circuit equivalence, cross-task cost savings, or cumulative capability. H08/H09 broad and R12 cumulative claims remain NOT_VERIFIED; no new learning.
- Verifier PASS 5/5: 6-file pre-run manifest hashes; source dataset + all 9 checkpoint/record hashes; independent per-seed metric replay max abs diff 0 (≤1e-10); analysis/criteria/verdict/ledger recomputed. No failure occurred.

## Artifacts
`src/r12c_freeze.py`, `src/r12c_circuit_reuse.py`, `src/r12c_verify.py`, config `configs/r12_circuit_reuse_v1.json`, `experiments/r12_circuit_reuse_v1/`, report `reports/R12_CIRCUIT_REUSE_V1.md`.
