# H06/R05/R12 per-task replay ratio v4 (5 seeds) — result report

Date: 2026-12-19 (Asia/Tokyo). Prereg: `../preregistration/H06_PA_PERTASK_V4.md`; experiment: `../experiments/h06_pa_pertask_v4/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H06_PA_PERTASK_V4_NOT_SUPPORTED`** under the frozen code criteria (`H06_PA4_NONE_SUPPORTED`). The ratio arms (2:1, 4:1) and equal-joint training passed all three gates on all five seeds (all-3 5/5; combined .00085–.00119 vs reference .17211), while the reference never learned B (0/5). They were still NOT_SUPPORTED because the frozen code uses the v32 **median** acquisition rule (TaskC median ≤ reference: .00085–.00171 vs .00068) while this prereg specifies a **pass-count** rule (C 5/5 = 5/5), under which they would be supported. Documented discrepancy; no frozen file altered. Independent verifier v4 PASS6/6 full replay max diff0; new attempts30; cumulative ledger3,029.

Also documented: `RATIO_2_1_W56` is identical to `RATIO_2_1_W28` because the frozen code ignores `cfg["arm_width"]` (width-56 arm not applied); `RATIO_1_0_W28` equals the reference by construction.

Fresh data seed2026132700, model seeds2026132701–2705. Width-28 core, three quadratic tasks A→B→C at 2,000 updates each (10 blocks×200). Ratio draws: phase2 A×a; phase3 A×a then B×b, gradient averaged; joint-balanced one draw per old task. lr.001, batch32, clip1, gate .01, CPU single thread/run9 workers. 30 runs all ok.

## Results (medians over5 seeds)

| Arm | A pass | A mean | B pass | B mean | C pass | C mean | All-3 pass | Combined | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| REPLAY_FIXED_W28 (reference) | 5/5 | 0.00052201 | 0/5 | 0.51541 | 5/5 | 0.00068101 | 0/5 | 0.17211 | 32.4 |
| RATIO_2_1_W28 | 5/5 | 0.00041267 | 5/5 | 0.0014893 | 5/5 | 0.0012275 | 5/5 | 0.001025 | 54.1 |
| RATIO_4_1_W28 | 5/5 | 0.00033833 | 5/5 | 0.0015768 | 5/5 | 0.0017125 | 5/5 | 0.0011922 | 79.4 |
| RATIO_1_0_W28 | 5/5 | 0.00052201 | 0/5 | 0.51541 | 5/5 | 0.00068101 | 0/5 | 0.17211 | 34.2 |
| RATIO_2_1_W56 | 5/5 | 0.00041267 | 5/5 | 0.0014893 | 5/5 | 0.0012275 | 5/5 | 0.001025 | 53.5 |
| JOINT_BALANCED_W28 | 5/5 | 0.00061653 | 5/5 | 0.00098256 | 5/5 | 0.00085313 | 5/5 | 0.00084548 | 39.3 |

- Code criteria vs reference: retention true and primary true for ratio/joint arms, acquisition false via median rule → all NOT_SUPPORTED; overall NOT_SUPPORTED.
- **Preregistered pass-count rule**: would give acquisition true (C 5≥5) for the all-3 arms → supported. Both readings reported; the frozen verdicts use the median rule.
- **Interpretation:** over five seeds, A-doubled replay and equal joint training keep all three gates passing on every seed (reference: B 0/5) - the strongest cumulative acquisition evidence in the series - but the strict median acquisition rule still blocks a formal verdict, and this is precisely the acquisition-criterion question that v4 preregistered. Width arm not applied (documented). Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h06g7_verify_v4.py`: **PASS 6/6** (`experiments/h06_pa_pertask_v4/verification.json`):10 pre-run text hashes + dataset SHA256 `dd8e1c31c5b222db1c49aced90e2f9093f5947fe1f2ec6908af9233dd8d3c126`; archive61 files/849,470 bytes full hashes;30-run grid all ok; full replay all30 matches recorded values max diff0; summary, criteria, verdicts and ledger(30 new,prior2999,cumulative3029) recomputed.
- Code: `src/h06g7_freeze.py`, `src/h06g7_runner.py`, `src/h06g7_runner_v2.py`, `src/h06g7_runner_v3.py`, `src/h06g7_archive_manifest.py`, `src/h06g7_verify.py`..`_v4.py`, reused frozen `src/h16_sync_model.py`/`src/model_kernel_v1.py`; config `configs/h06_pa_pertask_v4.json`; prereg `preregistration/H06_PA_PERTASK_V4.md`; experiment `experiments/h06_pa_pertask_v4/`; external archive `~/ARC_Library/ARC_AOS_h06_pa_pertask_v4`.
- Limits: synthetic shared-basis three-task quadratic proxy, plain torch core width28 (all arms; width56 arm not applied) horizon6, Phase1 2,000 + 2×10 blocks×200 =6,000 updates, 6 arms×5 fresh seeds, 9 parallel CPU workers, probe-state MDP; gate evaluated at block starts only; verifier replays evaluation episodes and closed-loop decisions; stored-data replay assumed free; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
