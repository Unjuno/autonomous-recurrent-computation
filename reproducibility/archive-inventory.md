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
