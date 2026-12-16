# Repository-wide work verification — 2026-12-16

Zero-new-learning verification of all published ARC-AOS artifacts. Script:
[`../src/verify_all_work.py`](../src/verify_all_work.py); machine-readable
result: [`ALL_WORK_VERIFICATION.json`](ALL_WORK_VERIFICATION.json).

## Result

**PASS 30/30 checks**, 0 new learning attempts, learning ledger unchanged at
**1,244/2000**. No training or replay of models was needed beyond reading
files and hashing them; prior independent verifier outputs were checked for
their recorded PASS states and re-checked against the current frozen files.

## What was verified

### 1. Original architecture unchanged

- `arc/core.py` text SHA256 (LF-normalized):
  `888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597` —
  matches the original baseline hash.

### 2. Frozen manifests (text hashes)

| Study | Manifest | Text files checked | Result |
|---|---|---:|---|
| Phase 1 v1 | `experiments/phase_01_exploration/phase1_manifest.json` | 12 | all match |
| Diagnostic v1 | `experiments/phase_01_diagnostic_v1/diagnostic_manifest.json` | 12 | all match |
| Kernel v1 | `experiments/phase_01_kernel_v1/kernel_manifest.json` | 23 | all match |
| Phase 2 fusion v1 | `experiments/phase_02_fusion_v1/phase2_manifest.json` | 25 | all match |
| H01 one-step square v1 | `experiments/h01_one_step_square_v1/h01_manifest.json` | 7 entries | all match |

Datasets and pre-run binaries also match their raw hashes:

- Phase 1 `data/explore.npz` (raw SHA256 `919dd48c…`);
- kernel v1 `explore/confirm/major.npz` (raw hashes `a40f1e3a…`, `350ab72e…`,
  `d0f9f652…`) plus all `pre_run_files_raw` entries
  (`equivalence.json`, `benchmark.csv`, etc.);
- Phase 2 `explore/confirm/major.npz` (raw hashes `9adaf53c…`, `24d8ecdb…`,
  `8744e8b1…`);
- diagnostic binary references (`phase_01_exploration/archive_manifest.csv`
  and Phase 1 `data/explore.npz`, raw hashes `2d9f7c1f…`, `919dd48c…`).

### 3. Complete external archive verification

Every row of each `archive_manifest.csv` was re-hashed from the external
archive and checked for both byte size and raw SHA256:

| Archive | External root | Files verified | Bytes verified | Mismatches |
|---|---|---:|---:|---:|
| Phase 1 v1 | `~/ARC_Library/ARC_AOS_phase1_v1` | 5,042 | 178,254,763 | 0 |
| Kernel v1 | `~/ARC_Library/ARC_AOS_phase1_kernel_v1` | 8,966 | 473,953,185 | 0 |
| Phase 2 fusion v1 | `~/ARC_Library/ARC_AOS_phase2_fusion_v1` | 3,106 | 153,380,197 | 0 |
| **Total** | | **17,114** | **805,588,145** | **0** |

This covers all external `.npz` checkpoints, run JSON records, datasets and
environment files listed in the three manifests.

### 4. Prior independent verification results

| Study | Verification file | Recorded result |
|---|---|---:|
| Phase 0 numerical verification | `experiments/phase_00_validation/verification.json` | PASS 49 checks, failed `[]` |
| Phase 1 v1 exploration | `experiments/phase_01_exploration/verification.json` | PASS 15 checks, failed `[]` (gate remains FAIL) |
| Diagnostic v1 | `experiments/phase_01_diagnostic_v1/verification.json` | PASS 11 checks, verdict `FUNCTION_EVALUATION_DOMINATED` |
| Kernel v1 | `experiments/phase_01_kernel_v1/verification.json` | PASS 20/20, cell `{width:56, family:nonpolynomial}`, confirm PASS, major PASS |
| Phase 2 fusion v1 | `experiments/phase_02_fusion_v1/verification.json` | PASS 17/17, selected `CAUSAL`, confirm PASS, major PASS |
| H01 one-step square v1 | `experiments/h01_one_step_square_v1/verification.json` | PASS 7/7, 0 new learning attempts |

### 5. Ledger and STATUS consistency

- Record counts in archive manifests: Phase 1 **180** + kernel v1 **320** +
  Phase 2 **744** = **1,244**; diagnostic v1 **0**; H01 **0**. Total
  **1,244/2000**, remaining **756**.
- `STATUS.json`: `learning_runs_started = learning_runs_completed = 1244`,
  `learning_run_cap = 2000`; kernel cumulative 500; Phase 2 cumulative 1,244;
  diagnostic verdict, Phase 2 stage PASS fields, H01 verifier PASS 7/7 and
  `source_documents_recoverable = false` all present and consistent.

### 6. Repository JSON and documentation links

- All repository JSON files under `research/adaptive_self_organization/` parse
  successfully.
- Relative Markdown links in the newly authored/edited documents
  (`experiments/h01_one_step_square_v1/README.md`,
  `reports/H01_ONE_STEP_SQUARE_V1.md`, `HYPOTHESIS_LEDGER.md`,
  `experiments/phase_02_fusion_v1/README.md`,
  `reports/PHASE2_FUSION_V1_RESULTS.md`, `research/README.md`) all resolve.

## Honest boundary

This verification checks **artifact integrity, recorded verifier results,
hashes, ledger arithmetic and documentation links**. It does not add new
scientific evidence beyond the previously verified experiments, does not
re-run the 1,244 training attempts, and does not verify the full contents of
the three user-attached MD documents (their text is not recoverable in this
session; see [`../HYPOTHESIS_LEDGER.md`](../HYPOTHESIS_LEDGER.md)). The only
new H-item evidence is the narrow zero-learning H01 verification.

## Reproduction

From `C:\Users\junny\ARC`:

```powershell
python research\adaptive_self_organization\src\h01_one_step_square_verify.py
python research\adaptive_self_organization\src\verify_all_work.py
```
