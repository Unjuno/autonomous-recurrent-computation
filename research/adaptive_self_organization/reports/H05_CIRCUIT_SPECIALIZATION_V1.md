# H05/H07 circuit-specialization ablation v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Preregistration:
[`../preregistration/H05_CIRCUIT_SPECIALIZATION_V1.md`](../preregistration/H05_CIRCUIT_SPECIALIZATION_V1.md);
experiment index:
[`../experiments/h05_circuit_specialization_v1/README.md`](../experiments/h05_circuit_specialization_v1/README.md);
ledger: [`../HYPOTHESIS_LEDGER.md`](../HYPOTHESIS_LEDGER.md).

## Verdict

**COMPLETE — `NO_CLEAR_OUTPUT_SPECIALIZATION_9_OF_12_CRITERION_NOT_MET`**
(independent verifier **PASS 8/8**; zero new learning attempts; ledger
1,244/2000).

In 12 frozen kernel-v1 A2 width-56 models (4 task families × 3 seeds), causal
single-neuron state ablation produced **no output-selective specialist-neuron
pattern** under the preregistered criterion: 0/12 models met the criterion,
and the top-10 most important hidden neurons for the three outputs overlapped
**more** than random expectation (median 3.83 vs 1.85; ratio 2.07).

## Design and metrics

- Checkpoints: exploration A2_N56, families polynomial / nonpolynomial /
  recurrent / mixed, seeds 2026122101–2103, update 06000 (12 models). Frozen
  test split (2048 rows), horizon 6, three outputs at columns 1/3/5.
- Forward implementation reproduced `src.model_kernel_v1.forward` exactly
  (max difference 0.0). Ablation: after each update's fixed φ + cubic
  correction, set one neuron's state column to zero; repeat for 6 updates.
  All 56 neurons were ablated; primary analysis excluded structurally
  privileged readout neurons 12 and 13 (54 hidden neurons).
- Impact = ablated test NMSE − baseline test NMSE per output. Top-10 neurons
  per output by impact (deterministic tie break); criterion = mean pairwise
  top-10 intersection < 50% of random expectation (0.5 × 100/54 = 0.926).
  Overall verdict needs ≥9/12 models.

## Results

| Metric (12 models) | Median | Notes |
|---|---:|---|
| Models meeting specialization criterion | **0/12** | overall verdict NOT_MET |
| Pairwise top-10 intersection (hidden) | **3.833** | random expectation 1.852; ratio 2.07 |
| Pairwise top-10 Jaccard | 0.246 | — |
| Effective neurons (hidden, 54 max) | 26.29 | entropy of positive mean impacts |
| Positive mean-impact hidden fraction | 1.000 | every hidden neuron's ablation increases mean error |

By family (3 seeds each): median top-10 intersection polynomial 5.00,
nonpolynomial 3.33, recurrent 3.67, mixed 3.67; baseline test pass 3/3 in all
families; all 12 baselines pass. All 672 ablation rows and metrics were
independently replayed (max impact diff 0.0; 8/8 checks PASS, including
checkpoint/dataset SHA256 and manifest hashes).

## Interpretation and limits

This is a **negative zero-learning probe** of the hypothesis that trained ARC
models contain output-selective specialist neurons (H05/H07, R03/R06). The
outputs are driven by broadly distributed, overlapping neuron sets rather than
distinct top contributor sets; every hidden neuron has a positive mean
ablation effect. It is consistent with Phase 2's finding that activation-shape
rows can be tied with little functional specificity: there is no evidence here
of specialized output circuits.

Limits: single-neuron state ablation only; 3 outputs; 3 seeds/family; one
task family per model; no cross-family transfer test, no multi-neuron or
path-level ablation, no measurement of information movement or circuit reuse,
no reward-driven formation. This does not prove specialist circuits are
impossible, and H04, H06, H08, H09, H14 and related R goals remain
NOT_VERIFIED. Any structural-reward/ablation study beyond this probe must be a
new separately preregistered version; remaining learning ledger budget 756/2000.

## Reproduction

```powershell
python research\adaptive_self_organization\src\h05_circuit_specialization.py
python research\adaptive_self_organization\src\h05_manifest.py
python research\adaptive_self_organization\src\h05_circuit_specialization_verify.py
```
