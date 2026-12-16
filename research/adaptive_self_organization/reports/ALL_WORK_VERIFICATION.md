# Repository-wide work verification — 2026-12-16

Zero-new-learning verification of all published ARC-AOS artifacts. Script:
[`../src/verify_all_work.py`](../src/verify_all_work.py); machine-readable
result: [`ALL_WORK_VERIFICATION.json`](ALL_WORK_VERIFICATION.json).

## Result

**PASS 77/77 checks**, learning ledger now **1,355/2000** (180 + 320 + 744 +
36 H03 + 48 H04/H06 + 9 H08/H09 + 6 H15 + 9 H15 scaling + 3 H11 runs;
remaining 645), including the zero-learning H14 effective-neuron analysis,
the H08/H09 basis-composite curriculum study, the H15 minimal pilot, H15
scaling pilot and H11 token-I/O parity prototype (each verifier PASS 6/6). No new training or model replay was
needed for this verification itself beyond reading files and hashing them;
prior independent verifier outputs were checked for their recorded PASS states
and re-checked against the current frozen files. This run includes the
zero-learning H01/H13/H12/H05 analyses and the 36-run H03 and 48-run H04/H06
training studies added on 2026-12-16.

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
| H13 memory accounting v1 | `experiments/h13_memory_accounting_v1/h13_manifest.json` | 7 entries | all match |
| H12 inference cost v1 | `experiments/h12_inference_cost_v1/h12_manifest.json` | 11 entries | all match |
| H05 circuit specialization v1 | `experiments/h05_circuit_specialization_v1/h05_manifest.json` | 8 entries | all match |
| H03 intermittent plasticity v1 | `experiments/h03_intermittent_plasticity_v1/h03_manifest.json` | 8 text files + fresh dataset | all match |
| H04/H06 aggregation cost v1 | `experiments/h04_h06_aggregation_cost_v1/h04_manifest.json` | 8 text files + fresh dataset | all match |
| H14 path optimization v1 | `experiments/h14_path_optimization_v1/h14_manifest.json` | 7 entries | all match |
| H08/H09 basis-composite v1 | `experiments/h08_h09_basis_composite_v1/h08_manifest.json` | 8 text files + fresh dataset | all match |
| H15 pilot v1 | `experiments/h15_looped_tf_pilot_v1/h15_manifest.json` | 9 text files + fresh dataset | all match |
| H15 scaling v1 | `experiments/h15_scaling_pilot_v1/h15_scaling_manifest.json` | 9 text files + fresh dataset | all match |
| H11 token-I/O parity v1 | `experiments/h11_token_io_parity_v1/h11_manifest.json` | 8 text files + fresh dataset | all match |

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
| H03 plasticity v1 | `~/ARC_Library/ARC_AOS_h03_plasticity_v1` | 73 | 894,149 | 0 |
| H04/H06 aggregation cost v1 | `~/ARC_Library/ARC_AOS_h04_h06_v1` | 97 | 834,333 | 0 |
| H08/H09 basis-composite v1 | `~/ARC_Library/ARC_AOS_h08_h09_v1` | 19 | 345,769 | 0 |
| H15 pilot v1 | `~/ARC_Library/ARC_AOS_h15_looped_tf_v1` | 13 | 227,301 | 0 |
| H15 scaling v1 | `~/ARC_Library/ARC_AOS_h15_scaling_v1` | 19 | 268,570 | 0 |
| H11 token-I/O v1 | `~/ARC_Library/ARC_AOS_h11_token_io_v1` | 7 | 102,206 | 0 |
| **Total** | | **17,342** | **808,260,473** | **0** |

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
| H13 memory accounting v1 | `experiments/h13_memory_accounting_v1/verification.json` | PASS 7/7, 0 new learning attempts |
| H12 inference cost v1 | `experiments/h12_inference_cost_v1/verification.json` | PASS 9/9 (v2), decision `H12_INFERENCE_COST_NOT_REDUCED`, 0 new learning attempts |
| H05 circuit specialization v1 | `experiments/h05_circuit_specialization_v1/verification.json` | PASS 8/8, verdict `NO_CLEAR_OUTPUT_SPECIALIZATION_9_OF_12_CRITERION_NOT_MET`, 0 new learning attempts |
| H03 intermittent plasticity v1 | `experiments/h03_intermittent_plasticity_v1/verification.json` | PASS 7/7, verdict `H03_INTERMITTENT_PLASTICITY_NOT_SUPPORTED`, 36 new learning attempts |
| H04/H06 aggregation cost v1 | `experiments/h04_h06_aggregation_cost_v1/verification.json` | PASS 7/7, H04 `H04_CAUSAL_AGGREGATION_SUPPORTED`, H06 `H06_WIRING_PROXY_REDUCED`, 48 new learning attempts |
| H14 path optimization v1 | `experiments/h14_path_optimization_v1/verification.json` | PASS 6/6, verdict `H14_PATH_OPTIMIZATION_SUPPORTED`, 0 new learning attempts |
| H08/H09 basis-composite v1 | `experiments/h08_h09_basis_composite_v1/verification.json` | PASS 6/6, H09 `H09_BASIS_REUSE_SUPPORTED`, H08 `H08_AUTONOMOUS_BASIS_NOT_VERIFIED`, 9 new learning attempts |
| H15 pilot v1 | `experiments/h15_looped_tf_pilot_v1/verification.json` | PASS 6/6 (v2), verdict `H15_PILOT_ARC_PARAM_EFFICIENT_NOT_SUPPORTED`, 6 new learning attempts |
| H15 scaling v1 | `experiments/h15_scaling_pilot_v1/verification.json` | PASS 6/6, verdict `H15_SCALING_ARC_PARAM_EFFICIENT_NOT_SUPPORTED`, 9 new learning attempts |
| H11 token-I/O parity v1 | `experiments/h11_token_io_parity_v1/verification.json` | PASS 6/6 (v2), verdict `H11_PARITY_NOT_LEARNED`, 3 new learning attempts |

### 5. Ledger and STATUS consistency

- Record counts in archive manifests: Phase 1 **180** + kernel v1 **320** +
  Phase 2 **744** + H03 **36** + H04/H06 **48** + H08/H09 **9** + H15 **6** +
  H15 scaling **9** + H11 **3** = **1,355**; zero-learning runs 0. Total
  **1,355/2000**, remaining **645**.
- `STATUS.json`: `learning_runs_started = learning_runs_completed = 1343`,
  `learning_run_cap = 2000`; cumulative path 500/1,244/1,280/1,328/1,337/1,343;
  all prior verifier PASS fields including H04/H06 7/7, H14 6/6, H08/H09 6/6,
  H15 6/6 (v2), R11 source-check fields and `source_documents_reshared = true`
  present and consistent.

### 6. Repository JSON and documentation links

- All repository JSON files under `research/adaptive_self_organization/` parse
  successfully.
- Relative Markdown links in the newly authored/edited documents
  (`experiments/h01_one_step_square_v1/README.md`,
  `reports/H01_ONE_STEP_SQUARE_V1.md`,
  `experiments/h13_memory_accounting_v1/README.md`,
  `reports/H13_MEMORY_ACCOUNTING_V1.md`,
  `experiments/h12_inference_cost_v1/README.md`,
  `reports/H12_INFERENCE_COST_V1.md`,
  `experiments/h05_circuit_specialization_v1/README.md`,
  `reports/H05_CIRCUIT_SPECIALIZATION_V1.md`,
  `experiments/h03_intermittent_plasticity_v1/README.md`,
  `reports/H03_INTERMITTENT_PLASTICITY_V1.md`,
  `experiments/h04_h06_aggregation_cost_v1/README.md`,
  `reports/H04_H06_AGGREGATION_COST_V1.md`,
  `reports/R11_SOURCE_CHECK_2026_12_16.md`, `HYPOTHESIS_LEDGER.md`,
  `experiments/phase_02_fusion_v1/README.md`,
  `reports/PHASE2_FUSION_V1_RESULTS.md`, `research/README.md`) all resolve.

### 7. Source-document follow-ups

- The three user documents were re-shared as text on 2026-12-16 and
  [`../HYPOTHESIS_LEDGER.md`](../HYPOTHESIS_LEDGER.md) was rewritten against
  their exact claims. H13 arithmetic and R11 source metadata/assumptions are
  verified; all remaining H/R items are explicitly classified as PARTIAL or
  NOT_VERIFIED in the ledger.
- H13: `4.00 GiB` vs `8.0 KiB`, ratio 524,288x, conditional `O(S)` vs `O(1)`
  verified by `h13_memory_accounting_verify.py` PASS 7/7.
- H12/R13 inference cost: 280 frozen kernel-v1 checkpoints measured
  (100 major + 180 exploration), verifier v2 PASS 9/9, decision
  `H12_INFERENCE_COST_NOT_REDUCED` (A2/A0 CPU ratio 1.4286, A2/A4 1.6667,
  A2/A1 1.0; test pass A2/A1 20/20 vs A0/A4/A3 0/20). Negative result for
  frozen K1 inference; preserved `attempt1_error.txt` and verifier v1 fail
  (`verification_v1_fail.json`).
- H05/H07 circuit specialization: 12 frozen A2 width-56 models, 672 neuron
  ablations, verifier PASS 8/8, verdict `NO_CLEAR_OUTPUT_SPECIALIZATION`
  (0/12 models; median top-10 overlap 3.833 vs 1.852 random, ratio 2.07;
  every hidden neuron positive mean impact). Negative narrow probe for
  output-selective specialist neurons.
- H03/R09 intermittent plasticity: new 36-run fresh width-14 K1 A2 study;
  verifier PASS 7/7; verdict `H03_INTERMITTENT_PLASTICITY_NOT_SUPPORTED`
  (ALWAYS 12/12 pass, median 0.000204; FROZEN 10/12, 0.001677, paired ratio
  4.075; PERIODIC 11/12, 0.000533). Schedule snapshot audit and archive
  73 files/894,149 bytes passed; ledger 1,280/2000.
- H04/H06 aggregation cost: new 48-run fresh width-14 K1 A2 study; verifier
  PASS 7/7; H04 `H04_CAUSAL_AGGREGATION_SUPPORTED` narrowly (CAUSAL_AGG 12/12
  pass, weighted coeff RMS 0.0129 vs 0.3482; SHAPE control 0.0071 but 11/12),
  H06 `H06_WIRING_PROXY_REDUCED` narrowly (MOVE_COST 12/12, mean|W| 0.1043 vs
  0.2246). Archive 97 files / 834,333 bytes passed; ledger 1,328/2000.
- H14/R10 path proxy: zero-learning re-analysis of 48 frozen H04/H06
  checkpoints; verifier PASS 6/6; verdict `H14_PATH_OPTIMIZATION_SUPPORTED`
  narrowly (MOVE_COST effective neurons 6.707 vs BASELINE 8.521, paired ratio
  median 0.830, 12/12 vs 12/12 test pass; width/horizon fixed).
- H08/H09 basis-composite: 9 fresh runs; verifier PASS 6/6; H09
  `H09_BASIS_REUSE_SUPPORTED` narrowly (PRETRAIN 3/3, median 0.000683 vs
  SCRATCH-3000 0.002757, paired ratio 0.210; retention collapsed 3.689 vs
  0.000471; equal-total-6000 no gain), H08 `H08_AUTONOMOUS_BASIS_NOT_VERIFIED`.
  Archive 19 files / 345,769 bytes passed; ledger 1,337/2000.
- H15/R16/R17 scaling pilot: 9 fresh runs; verifier PASS 6/6; all 3/3 test
  pass; medians ARC_N14 0.0002487, ARC_N28 0.0002888, LOOPED_TF_N28_D8
  0.0024726; verdict `H15_SCALING_ARC_PARAM_EFFICIENT_NOT_SUPPORTED` (params
  1008 vs 849); archive 19 files / 268,570 bytes; ledger 1,352/2000.
- H11/R14/R15 token-I/O parity: 3 fresh runs; verifier v2 PASS 6/6; verdict
  `H11_PARITY_NOT_LEARNED` (val acc 0.521–0.551; test acc 0.486–0.515 at all
  lengths); archive 7 files / 102,206 bytes; ledger 1,355/2000.
- R11: arXiv:2610.39302 title/authors/assumptions checked in
  `reports/R11_SOURCE_CHECK_2026_12_16.md`; no independent theorem re-proof
  and no ARC JEPA experiment.

## Honest boundary

This verification checks **artifact integrity, recorded verifier results,
hashes, ledger arithmetic and documentation links**. It does not add new
scientific evidence beyond the verified experiments and the zero-learning H01
and H13 checks, does not re-run the 1,244 training attempts, and does not
re-prove the R11 paper's theorems. All capability claims about KV-cache-free
language modeling, long-context memory, inference speed, circuit sharing or
architecture superiority remain unverified as recorded in the ledger.

## Reproduction

From `C:\Users\junny\ARC`:

```powershell
python research\adaptive_self_organization\src\h01_one_step_square_verify.py
python research\adaptive_self_organization\src\h13_memory_accounting_verify.py
python research\adaptive_self_organization\src\h12_inference_cost_verify_v2.py
python research\adaptive_self_organization\src\h05_circuit_specialization_verify.py
python research\adaptive_self_organization\src\h03_verify.py
python research\adaptive_self_organization\src\h04_verify.py
python research\adaptive_self_organization\src\h14_path_optimization_verify.py
python research\adaptive_self_organization\src\h08_verify.py
python research\adaptive_self_organization\src\verify_all_work.py
```
