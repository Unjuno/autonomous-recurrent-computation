# Historical archive inventory

The following original archives were available and passed ZIP decompression/CRC checks during the initial repository organization. CRC checks detect archive corruption; they do not independently establish the validity of scientific claims.

| Original archive | Study |
|---|---|
| NN_RESEARCH_HANDOFF_FULL_20261214.zip | Initial research handoff, historical records and analytic reference |
| NN_TIME_REWARD_RESEARCH_20261214.zip | Temporal reward comparison |
| NN_TIME_WINDOW_ANNEALING_20261214.zip | Annealing and timing studies |
| NN_POINT_REWARD_PILOT.zip | Unordered point supervision |
| NN_POINT_REWARD_SCALING_20261214.zip | Initial dense scaling |
| NN_MINIMAL_RESPONSE_20261214.zip | Minimal teacher-response combinations |
| NN_MICRO_REWARD_1200.zip | 1–10-edge sparse micro study |
| NN_REWARD_OPTIMIZER_V1_20261214.zip | Candidate reward optimization |
| NN_REWARD_OPTIMIZER_SCALING_V2_V3_20261214.zip | Compute-matched v2/v3 scaling |

The original filenames identify locally retained evidence, not GitHub download links. The first public commit intentionally excludes bulk model checkpoints and the large original archive bundles. The public clean reference and rounded compact result summaries are separate from these historical artifacts.

For exact historical re-execution, use the original archive's README/PLAN, original scripts, matching dataset files, and its recorded runtime environment. Retain failed trials and report whether a reproduction matches seeds, budgets, precision, and software versions. Do not infer that a passing reference test reproduces a training sweep.

## Subsequent ARC study bundles

All 18 archive SHA-256 digests below were recomputed from accessible archive bytes during the 2026-12-15 repository update; the twelve newer bundles also passed complete ZIP CRC testing. CRC counts below include all non-directory entries, including manifests themselves; they are not counts of independent experiments.

| Archive | Bytes | ZIP file entries |
|---|---:|---:|
| ARC_SEQUENCE_PILOT_20261214.zip | 2871631 | 83 |
| ARC_TINYSTORIES_1M_PILOT.zip | 3628580 | 100 |
| ARC_LANGUAGE_REWARD_20261215.zip | 9702590 | 189 |
| ARC_CONDITIONAL_REWARD_20261215.zip | 13310336 | 190 |
| ARC_LONG_HORIZON_HOLD_SWITCH_20261215.zip | 102618419 | 228 |
| ARC_REVERSE_REWARD_20261215.zip | 58069022 | 850 |
| ARC_FIT_DIAGNOSIS_20261215.zip | 54571965 | 494 |
| ARC_AMORTIZATION_20261215.zip | 40165006 | 146 |
| ARC_LENGTH_COST_20261215.zip | 63641511 | 83 |
| ARC_EXPRESSIVITY_20261215.zip | 2913089 | 118 |
| ARC_WIDTH_LEARNING_20261215.zip | 15956419 | 70 |
| ARC_ANALYTIC_DIFFICULTY_20261215.zip | 27075580 | 444 |

[ARC archive SHA-256 manifest](ARC_SHA256SUMS.txt) also covers the six previously published reward study bundles. Source archives are retained outside GitHub. Reports and CSV/JSON exports in `research/` may have formatting normalization during text extraction. The archive bytes, not those exports, are authoritative for exact provenance, full datasets, scripts, checkpoints, and verification logs. No original TinyStories teacher checkpoint is redistributed. No entire training sweep was rerun for this publication.
