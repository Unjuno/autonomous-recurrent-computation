# ARC-AOS Phase 2 fusion v1 — preregistered prototype-fusion pilot

Status: **COMPLETE — full three-stage protocol PASS under the separately
preregistered phase2_fusion_v1 implementation.** Exploration gate PASS (4/5
arms eligible, `NONE` ineligible by construction; selected `CAUSAL` by the frozen
ranking), fresh 8-seed confirmation PASS (selected arm 32/32 held-out test
successes, 8/8 in every family), fresh 20-seed major confirmation PASS (80/80
held-out test successes, 20/20 in every family). Independent final verifier v2:
**PASS 17/17**. New learning attempts: **744** (72 exploration + 192
confirmation + 480 major); cumulative ARC-AOS ledger **1,244/2000**.

This version is separate from Phase 1 v1, diagnostic v1 and kernel v1. It does
**not** change or rescue Phase 1 v1 (exploration FAIL, 0/12 eligible cells,
confirmation/major NOT_RUN), the diagnostic-v1 verdict
(`FUNCTION_EVALUATION_DOMINATED`), or kernel-v1 (`PASS`, implementation/cell
specific). Results are limited to the frozen width-56 A2 K1 base, prototype
budget K=28, four finite synthetic task families, fresh seeds and measured
per-process CPU on one machine/backend. They do **not** establish circuit
sharing, functional specialization, causal-grouping superiority, runtime
speedup, hardware-independent efficiency, Phase 3 authorization or superiority
over other architectures.

Preregistration: [`../../preregistration/PHASE2_FUSION_V1.md`](../../preregistration/PHASE2_FUSION_V1.md);
config: [`../../configs/phase2_fusion_v1.json`](../../configs/phase2_fusion_v1.json);
pre-run freeze: [`phase2_manifest.json`](phase2_manifest.json);
full result report: [`../../reports/PHASE2_FUSION_V1_RESULTS.md`](../../reports/PHASE2_FUSION_V1_RESULTS.md).

## Question and frozen design

The pilot asks a bounded operational version of the ROADMAP Phase 2 question:
can a trained A2 per-neuron adaptive-activation model (width 56, frozen K1
local cubic kernel) be compressed post-training from 56 distinct learned
activation-shape rows to 28 shared prototypes — by shape similarity, causal
ablation-profile similarity, resource-only pairing, or shape+causal combined —
then jointly fine-tuned for a fixed budget, while all three active outputs of
all four task families satisfy task NMSE <= 0.01, each output retains at least
95% of its pre-fusion variance (retention NMSE <= 0.05), and the
activation-shape resource is reduced by at least 30%?

Held fixed: dense asymmetric self-connected `W`; one-shot initial input;
synchronous updates; fixed readout `(h[12]-h[13])/sqrt(2)`; no attention,
router, inference gates, learned readout, hidden-state targets, input
reinjection, or `W` mask/sparsity. Fusion only ties activation-coefficient rows;
`W` remains dense and is fine-tuned jointly. No projection or regularizer is
added.

Base models are A2 with 8 anchored cubic coefficients per neuron, trained from
scratch for 6,000 updates (batch 32, Adam lr 0.001, gradient clip 1.0, no early
stop). The base final checkpoint defines the **old function**. After the base
model is fixed, five arms run from the identical base `W` and coefficient rows
with fresh Adam state for 2,000 updates (checkpoints at 0/1,000/2,000):

- **NONE** (identity control): K=56, 0% activation-shape reduction.
- **SHAPE**: K=28; average-linkage clustering on 121-point shape distance.
- **CAUSAL**: K=28; average-linkage clustering on three-vector validation
  ablation profiles (task-NMSE increase when one coefficient row is zeroed).
- **RESOURCE**: K=28; deterministic index pairing `j` with `j+28`, no shape or
  causal information.
- **COMBINED**: K=28; average of normalized shape and causal distance matrices.

Assignments are fixed during fine-tuning; prototypes start as cluster means.
Test data are never used for training, clustering, prototype initialization or
causal profiles.

Fresh seeds are disjoint from Phase 1 v1 and kernel v1: data seeds
`2026122400`/`2026122500`/`2026122600`; model seeds `2026122401..2403`
(explore), `2026122501..2508` (confirm), `2026122601..2620` (major). Dataset raw
SHA256: explore `9adaf53c…`, confirm `24d8ecdb…`, major `8744e8b1…` (full hashes
in `phase2_manifest.json`).

## Frozen results

### Exploration (72 runs, 3 workers, all `ok`, 228 checkpoints)

- Eligible arms: **4/5** (`NONE` cannot meet the 30% resource reduction; its
  quality and retention were otherwise fine). Selected arm by the frozen rule
  (ascending worst validation retention, then worst validation task NMSE):
  **`CAUSAL`**, worst retention NMSE 0.003114, worst task NMSE 0.002664.
- Ranks of the eligible arms: `CAUSAL` 1 (0.003114 / 0.002664), `RESOURCE` 2
  (0.003380 / 0.002660), `COMBINED` 3 (0.003956 / 0.003111), `SHAPE` 4
  (0.004510 / 0.003629). All four succeeded 12/12 on validation.
- `NONE` succeeded 0/12 only because its activation-shape reduction is 0.0;
  its task NMSEs (worst 0.001764) and retention NMSEs (worst 0.002120) were
  inside the quality gates.

### Fresh 8-seed confirmation (192 runs, 1 worker, all `ok`, 608 checkpoints)

- Selected `CAUSAL`: **32/32** held-out test successes (8/8 in each family);
  worst test task NMSE 0.001534, worst test retention NMSE 0.019528.
- All arms for context: `SHAPE` 32/32, `RESOURCE` 32/32, `COMBINED` 32/32;
  `NONE` 0/32 (resource gate only). All 32 base records were `ok` and complete;
  31/32 passed the base final validation gate and 31/32 the final test gate.
  One `mixed` base (`s2026122502`) finished 6,000 updates but missed the final
  output-3 gate (test NMSE 0.0241). Its dependent fusion runs still passed and
  are reported; the base was not dropped.

### Fresh 20-seed major confirmation (480 runs, 1 worker, all `ok`, 1,520 checkpoints)

- Selected `CAUSAL`: **80/80** held-out test successes (20/20 in each family);
  worst test task NMSE 0.004745, worst test retention NMSE 0.013085.
- All arms for context: `SHAPE` 80/80, `COMBINED` 80/80, `RESOURCE` **79/80**
  (one `mixed` seed `s2026122614` failed the task gate: output-3 test NMSE
  0.011734 > 0.01, retention 0.0110); `NONE` 0/80 (resource gate only).
- Base validity: all 80 base records `ok` and 6,000 updates complete. Final
  base gates: 79/80 validation, 78/80 test. The two misses were `mixed` seeds
  `s2026122613` (validation and test output-3 NMSE 0.0122/0.0125) and
  `s2026122619` (test output-3 NMSE 0.0100, just above the gate). These are
  preserved; failures are never dropped.
- Median per-run wall/process CPU (context only): base 5.867 s CPU / 5.956 s
  wall per 6,000 updates; fusion 2.219 s CPU / 2.274 s wall per 2,000 updates.
  Fusion costs are for a different update budget and are **not** a speedup
  claim.

## Resource accounting

For `NONE`, activation-shape coefficients are 56x8 = 448. For every K=28 arm
they are 28x8 = 224: a real 50% reduction in trainable activation-shape
coefficients and 48.4% fewer stored activation-metadata bytes (1,848 vs 3,584
bytes, including 56 assignment bytes). Total trainable W+shape parameters fall
from 3,584 to 3,360 (6.25%). No runtime-speedup claim is made. The 30% gate is
met only by the four K=28 arms.

## Verification and preserved failures

The pre-run prototype-equivalence check passed 5/5 at zero learning (identity
equals the frozen K1 kernel exactly; tied expansion matches dense evaluation to
8.3e-17; finite-difference gradient errors < 3.4e-11; permutation equivariance
exact; zero-origin/validation guards). Its earlier 4/5 version is preserved in
[`proto_verification_v1_fail.json`](proto_verification_v1_fail.json).

The frozen v1 verifier `src/phase2_verify.py` FAILed at confirmation only
because it read a nonexistent `final_val_task_nmse` field for `NONE`. The fail
artifact is preserved as [`verification_v1_fail.json`](verification_v1_fail.json)
/ [`verification_v1_fail.csv`](verification_v1_fail.csv). The new
`src/phase2_verify_v2.py` changes only that field name to the actual
`final_val_nmse`; thresholds, records and decisions are unchanged. Final
[`verification.json`](verification.json) / [`verification.csv`](verification.csv):
**PASS 17/17**, including manifest hashes, frozen dataset regeneration,
fresh-seed disjointness, prior v1/diagnostic/kernel-v1 invariance, all 744 run
records and 2,356 checkpoint replays, independent fusion-initialization and
clustering reproduction, resource accounting, exploration/confirmation/major
decision recomputation, archive-manifest integrity and ledger 500+744 =
1,244/2000.

## Published artifacts

- [`phase2_manifest.json`](phase2_manifest.json): pre-run frozen hashes (25 text
  files, 3 datasets, 2 pre-run verification files); unmodified since commit
  `1d826ea`.
- [`explore_runner.log`](explore_runner.log), [`base_runs.csv`](base_runs.csv),
  [`fusion_runs.csv`](fusion_runs.csv),
  [`base_histories.csv`](base_histories.csv),
  [`fusion_histories.csv`](fusion_histories.csv),
  [`explore_analysis.json`](explore_analysis.json),
  [`explore_selection.json`](explore_selection.json): exploration records.
- [`confirm_runner.log`](confirm_runner.log),
  [`confirm_base_runs.csv`](confirm_base_runs.csv),
  [`confirm_fusion_runs.csv`](confirm_fusion_runs.csv),
  [`confirm_base_histories.csv`](confirm_base_histories.csv),
  [`confirm_fusion_histories.csv`](confirm_fusion_histories.csv),
  [`confirm_analysis.json`](confirm_analysis.json): confirmation records.
- [`major_runner.log`](major_runner.log),
  [`major_base_runs.csv`](major_base_runs.csv),
  [`major_fusion_runs.csv`](major_fusion_runs.csv),
  [`major_base_histories.csv`](major_base_histories.csv),
  [`major_fusion_histories.csv`](major_fusion_histories.csv),
  [`major_analysis.json`](major_analysis.json): major records.
- [`proto_verification.json`](proto_verification.json),
  [`proto_verification_v1_fail.json`](proto_verification_v1_fail.json): pre-run
  prototype checks; prior fail preserved.
- [`verification.json`](verification.json), [`verification.csv`](verification.csv):
  final verifier v2 result; the v1 verifier fail is preserved as above.
- [`archive_manifest.csv`](archive_manifest.csv): path, bytes and raw SHA256 for
  all 3,106 files in external archive `~/ARC_Library/ARC_AOS_phase2_fusion_v1`
  (153,380,197 bytes: 3 frozen datasets, 744 run JSON records, 2,356 `.npz`
  checkpoints, 3 environment JSON files). Full checkpoints remain external.

Totals: process CPU sum 2,136.90 s (225.12 exploration + 541.70 confirmation +
1,370.08 major); sum per-run wall 2,183.69 s. Elapsed wall spans 77.8 s
(exploration, 3 workers), 554.4 s (confirmation, 1 worker) and 1,400.5 s
(major, 1 worker).

## Reproducibility commands

From the repository root `C:\Users\junny\ARC`:

```powershell
python research\adaptive_self_organization\src\phase2_analyze.py --stage explore
python research\adaptive_self_organization\src\phase2_analyze.py --stage confirm
python research\adaptive_self_organization\src\phase2_analyze.py --stage major
python research\adaptive_self_organization\src\phase2_archive_manifest.py
python research\adaptive_self_organization\src\phase2_verify_v2.py
```

Do not rerun training into the existing archive unless intentionally reproducing
in a new archive. Frozen source files listed in `phase2_manifest.json` must not
be edited.

## Continuation boundary

The phase2_fusion_v1 protocol ends here. Its PASS is implementation-,
width-, prototype-budget-, task- and backend-specific. It demonstrates that
post-training activation-shape parameter tying to K=28 can preserve the tested
tasks and their old outputs under joint short fine-tuning; it does not show that
neurons formed specialized circuits, that causal grouping is necessary (shape,
combined and even resource-only pairing passed), that shared computation was
reused, or that inference/training is faster or cheaper in wall-clock terms.
Any new arm, K value, width, task, GPU backend or Phase 3 question must be a new
separately preregistered version with its own frozen plan, config, fresh seeds,
bounded run counter and independent verification before training.
