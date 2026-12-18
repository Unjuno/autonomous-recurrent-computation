# H06/R05/R12 per-task replay ratio v3 (wider core) — result report

Date: 2026-12-19 (Asia/Tokyo). Prereg: `../preregistration/H06_PA_PERTASK_V3.md`; experiment: `../experiments/h06_pa_pertask_v3/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H06_PA_PERTASK_V3_NOT_SUPPORTED`** under the frozen criteria, but with the **strongest substantive result in the series**: `PER_TASK_RATIO` passed all three task gates on all three seeds (A .00035895, B .00092322, C .00064554, all 3/3; all-three pass 3/3; combined .00061002 vs reference .35194) and retained old tasks (B 3/3 vs reference 0/3). It was marked NOT_SUPPORTED only because the frozen acquisition criterion requires the TaskC median ≤ the reference (.00052979) and it is slightly higher (.00064554) although C passes 3/3 in both. GATE/FLOOR also fail acquisition. Independent verifier PASS6/6 full replay incl closed-loop decisions max diff0; new attempts12; cumulative ledger2,999.

Fresh data seed2026132600, model seeds2026132601–2603. Width-28 core, three quadratic tasks A→B→C at 2,000 updates each (10 blocks×200). Block replay: fixed r1; gate .01; floor controller; per-task ratio r=2 in Phase2 and r=3 (A,B,A) in Phase3. lr.001, batch32, clip1, gate .01, CPU single thread/run9 workers. 12 runs all ok.

## Results (medians over3 seeds)

| Arm | A pass | A mean | B pass | B mean | C pass | C mean | All-3 pass | Combined | Replay-on fraction | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| REPLAY_FIXED (reference) | 3/3 | 0.00071272 | 0/3 | 1.0546 | 3/3 | **0.00052979** | 0 | 0.35194 | 1.00 | 33.6 |
| GATE_T001 | 3/3 | 0.00061823 | 0/3 | 0.83468 | 3/3 | 0.0010569 | 0 | 0.27922 | 0.68 | 29.6 |
| FLOOR_REPLAY | 3/3 | 0.00058541 | 0/3 | 0.78828 | 3/3 | 0.00096508 | 0 | 0.26328 | 0.73 | 30.9 |
| PER_TASK_RATIO | 3/3 | **0.00035895** | **3/3** | **0.00092322** | 3/3 | 0.00064554 | **3/3** | **0.00061002** | 1.00 | 52.5 |

- Criteria vs REPLAY_FIXED: PER_TASK_RATIO old-task retention true (B 3/3 vs 0/3, both medians lower), composite true (all-three 3/3 vs 0/3; combined .00061 vs .352), acquisition false only via the C-median technicality (.00064554 > .00052979 while C pass is 3/3 vs 3/3) → NOT_SUPPORTED under the frozen rule; GATE/FLOOR also not supported (acquisition false, combined improved) → overall NOT_SUPPORTED.
- **Interpretation:** width 28 makes the intermediate task learnable, and doubling TaskA replay produces the first all-three-gates-on-all-seeds solution in the series (combined error 580× lower than fixed replay), though the pre-registered TaskC-median criterion does not credit it. This is the clearest evidence that the "slightly wrong method" is about replay allocation and core width, not synchronization. Still a 3-seed synthetic proxy. Broad H06/R05/R12/H16/final targets NOT_VERIFIED.
- **Next hypotheses:** preregister acquisition as C pass count ≥ reference (or all-three-pass as primary); per-task ratio vectors 1:0/2:1/4:1; width 28 vs 56; 5+ seeds; combine with joint balanced multi-task.

## Verification and artifacts

- Independent verifier `src/h06g6_verify.py`: **PASS 6/6** (`experiments/h06_pa_pertask_v3/verification.json`):10 pre-run text hashes + dataset SHA256 `62e7ac8494687fa470cf9859c08624522ea9b0e9952ba4600c4336e5cb0fd8a6`; archive25 files/599,186 bytes full hashes;12-run grid all ok; full replay incl closed-loop decisions matches first B-gate block, replay counts, traces, checkpoints, metrics, combined, all-three and diagnostics max diff0; summary, criteria, verdicts and ledger(12 new,prior2987,cumulative2999) recomputed.
- Code: `src/h06g6_freeze.py`, `src/h06g6_runner.py`, `src/h06g6_runner_v2.py`, `src/h06g6_archive_manifest.py`, `src/h06g6_verify.py`, reused frozen `src/h16_sync_model.py`/`src/model_kernel_v1.py`; config `configs/h06_pa_pertask_v3.json`; prereg `preregistration/H06_PA_PERTASK_V3.md`; experiment `experiments/h06_pa_pertask_v3/`; external archive `~/ARC_Library/ARC_AOS_h06_pa_pertask_v3`.
- Limits: synthetic shared-basis three-task quadratic proxy, plain torch core width28 horizon6, Phase1 2,000 + 2×10 blocks×200 =6,000 updates, 4 arms×3 fresh seeds, 9 parallel CPU workers, probe-state MDP; gate/floor evaluated at block starts only; verifier replays evaluation episodes and closed-loop decisions; stored-data replay assumed free; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
