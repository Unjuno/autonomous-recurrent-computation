# H05/H07 circuit-specialization ablation v1 — zero-learning analysis

Status: **COMPLETE — verdict `NO_CLEAR_OUTPUT_SPECIALIZATION_9_OF_12_CRITERION_NOT_MET`**;
independent verifier **PASS 8/8**. Zero new learning attempts; ARC-AOS ledger
remains **1,244/2000**.

Files:

- [`result.json`](result.json): protocol, summary, verdict and limits.
- [`models.csv`](models.csv): 12 model-level metrics.
- [`impacts.csv`](impacts.csv): 672 neuron ablation impact rows (56 neurons × 12 models).
- [`h05_manifest.json`](h05_manifest.json): 8 frozen hashes (including unchanged `arc/core.py`).
- [`verification.json`](verification.json): independent replay output.
- Preregistration: [`../../preregistration/H05_CIRCUIT_SPECIALIZATION_V1.md`](../../preregistration/H05_CIRCUIT_SPECIALIZATION_V1.md)
- Full report: [`../../reports/H05_CIRCUIT_SPECIALIZATION_V1.md`](../../reports/H05_CIRCUIT_SPECIALIZATION_V1.md)

## Question and design

Do frozen kernel-v1 A2 width-56 exploration models (4 families × 3 seeds = 12
models) show output-selective causal neurons under single-neuron state
ablation, as suggested by H05/H07/R03/R06? Each neuron's state column is set to
zero after every one of the 6 updates; test NMSE increase per output (3
outputs) gives a 56×3 impact matrix. Primary analysis excludes readout
neurons 12 and 13 (54 hidden neurons). For each model: top-10 neuron sets per
output, pairwise top-10 overlap vs random expectation 100/54 = 1.852, effective
neuron count, positive-impact fraction. Criterion: mean overlap < 0.5 × random
expectation (< 0.926); overall verdict requires >=9/12 models.

## Results

- Models meeting criterion: **0/12** → `NO_CLEAR_OUTPUT_SPECIALIZATION_9_OF_12_CRITERION_NOT_MET`.
- Median pairwise top-10 intersection: **3.833** vs random expectation 1.852
  (**ratio 2.07**; outputs share *more* top neurons than chance, opposite of
  output specialization).
- Median top-10 Jaccard: 0.246; median effective neurons 26.29 / 54;
  positive mean-impact hidden-neuron fraction = 1.0 in every model (every
  hidden neuron's ablation increases mean error).
- Per-family median top-10 overlap: polynomial 5.00, nonpolynomial 3.33,
  recurrent 3.67, mixed 3.67; baseline test pass 3/3 in every family.
- Independent verifier PASS 8/8: dataset/checkpoint hashes, baseline forward
  match 0.0, full 672-ablation replay max diff 0.0, metrics, verdict and
  manifest hashes.

## Limits

Single-neuron state ablation only; 3 outputs; 3 seeds/family; one family per
model; no cross-family transfer, multi-neuron/circuit ablation, reward
experiment or information-movement cost. This is a negative probe for
output-selective specialist neurons in 12 frozen width-56 models; it does not
prove specialist circuits are impossible and does not verify autonomous circuit
formation, circuit sharing, H03–H09 or R03–R12/R17.

## Reproduction

```powershell
python research\adaptive_self_organization\src\h05_circuit_specialization.py
python research\adaptive_self_organization\src\h05_manifest.py
python research\adaptive_self_organization\src\h05_circuit_specialization_verify.py
```
