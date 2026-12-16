# H05/H07 circuit-specialization ablation v1 — zero-learning preregistration

Status: fixed before running the analysis. Date 2026-12-16 Asia/Tokyo. This is
a **zero-new-learning** causal-ablation analysis of existing frozen kernel-v1
A2 checkpoints. It creates no task-learning attempts and does not change the
ARC-AOS ledger (currently 1,244/2000).

## Question

The source H05/H07 and R03/R06 documents propose that specialist circuits with
overlapping/intermediate regions may form autonomously. Before any new
training, do the already trained A2 adaptive models show **output-selective
causal neurons** under neuron-state ablation, or are neuron contributions
distributed without clear output specialization?

This is a narrow probe: it measures causal output-specificity inside existing
trained models. It does not show task-family specialization across separately
trained models, circuit reuse, information movement, or reward-driven
formation.

## Frozen inputs

- External archive `~/ARC_Library/ARC_AOS_phase1_kernel_v1`, frozen
  `kernel_manifest.json` and `archive_manifest.csv`.
- Twelve frozen A2 checkpoints from the **exploration** stage at width 56:
  families `polynomial`, `nonpolynomial`, `recurrent`, `mixed` x seeds
  `2026122101, 2026122102, 2026122103`, final update `06000`.
- Frozen exploration dataset `data/explore.npz` (`raw_test`, `{family}_test`,
  train targets for `invvar` as runner: `1/var(train, ddof=0)`). Each
  checkpoint and dataset raw SHA256 must match the frozen manifests.
- Horizon `T=6`; active output columns 1,3,5 (internal times 2,4,6). A2 uses
  `src/model_kernel_v1.py` internals: `_phi0_value`, `_poly_coeffs`,
  `_index_base`, `_interval_data`, fixed readout
  `(h[12]-h[13])/sqrt(2)`.

## Frozen protocol

- Reproduce the K1 A2 forward exactly; baseline replay must match
  `src.model_kernel_v1.forward(x,w,c,6,"A2")` with max absolute output
  difference <= `1e-12`.
- **Neuron-state ablation:** after each update's activation (fixed φ plus
  learned cubic correction), set the ablated neuron's state column to zero
  before the next linear update; repeat for all 6 updates. Ablate each of the
  56 neurons one at a time (including readout coordinates for context).
- Baseline and ablated test NMSE per output use the frozen test split (2048
  rows), active columns 1,3,5, and train-variance `invvar`.
  `impact[j,o] = NMSE_ablated(j,o) - NMSE_baseline(o)`.
- **Primary analysis excludes structurally privileged readout neurons 12 and
  13** (54 hidden neurons); all-56 results are secondary context.
- Per model metrics (hidden neurons, H=54):
  - `effective_neurons = exp(-sum p log p)`, `p_j = max(mean_o impact[j,o],0) /
    sum_k max(mean_o impact[k,o],0)` (0 if sum is 0);
  - fraction of hidden neurons with positive mean impact;
  - for each output `o`, deterministic top-10 hidden neurons by `impact[j,o]`
    descending, ties by ascending neuron index;
  - pairwise top-10 intersection `|A_o ∩ A_o'|` and Jaccard
    `|∩|/|∪|` for the 3 output pairs; mean intersection and mean Jaccard;
  - random-set expected intersection = `10*10/54 = 1.851851...`;
  - counts of hidden neurons appearing in exactly 1, 2, or 3 top-10 sets.
- **Per-model specialization criterion:** `OUTPUT_SPECIALIZATION_OBSERVED`
  iff mean pairwise top-10 intersection is below 50% of the random-set
  expectation (`< 0.925925...`). Otherwise `NO_CLEAR_OUTPUT_SPECIALIZATION`.
- **Overall verdict (12 models):**
  - `OUTPUT_SPECIALIZATION_OBSERVED` if at least 9/12 models meet the per-model
    criterion;
  - otherwise `NO_CLEAR_OUTPUT_SPECIALIZATION_9_OF_12_CRITERION_NOT_MET`.
  No threshold or model is changed after seeing results.

## Limits and non-claims

Single-neuron state ablation in 12 frozen width-56 models with 3 outputs, 3
seeds/family, one task family per model; no cross-family transfer, no
multi-neuron/circuit ablation, no reward experiment, no information-movement
cost. Negative output-specialization would not prove specialist circuits are
impossible; positive output-specialization would not show autonomous circuit
formation or circuit sharing. `arc/core.py` unchanged; no new learning.

## Artifacts

- `src/h05_circuit_specialization.py` — analysis.
- `src/h05_circuit_specialization_verify.py` — independent replay.
- `src/h05_manifest.py` — frozen hash manifest after outputs exist.
- `experiments/h05_circuit_specialization_v1/` — `result.json`,
  `models.csv`, `impacts.csv`, manifest, verifier output, README.
- `reports/H05_CIRCUIT_SPECIALIZATION_V1.md` — result report.
