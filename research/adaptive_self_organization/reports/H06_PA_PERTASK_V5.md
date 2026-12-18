# H06/R05/R12 per-task replay ratio v5 (6 seeds, applied width) — result report

Date: 2026-12-19 (Asia/Tokyo). Prereg: `../preregistration/H06_PA_PERTASK_V5.md`; experiment: `../experiments/h06_pa_pertask_v5/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H06_PA_PERTASK_V5_SUPPORTED`** (`H06_PA5_ANY_SUPPORTED`). With the pass-count acquisition rule (as preregistered in v4/v5) and the per-arm width actually applied, `RATIO_2_1_W28` and `RATIO_2_1_W56` are SUPPORTED: old tasks retained (TaskB 6/6 vs 0/6; A/B medians lower), TaskC pass count preserved (6/6), and primary improved (all-three 6/6 vs 0/6; combined .0010045 / **.00041927** vs .15581). Width 56 clearly beats 28. `JOINT_BALANCED_W28` NOT_SUPPORTED (TaskA median .00082228 > reference .00074459). Multivariate final-feature diagnostics NOT_SUPPORTED (LOO Spearman .346, R² −.209). Independent verifier v6 PASS6/6 full replay max diff0; new attempts24; cumulative ledger3,053.

Fresh data seed2026132800, model seeds2026132801–2806. Three quadratic tasks A→B→C at 2,000 updates each (10 blocks×200); per-arm width 28/56 applied from run start; ratio 2:1 draws A×2 (Phase2) and A×2,B×1 (Phase3) averaged; joint-balanced one draw per old task. lr.001, batch32, clip1, gate .01, CPU single thread/run9 workers. 24 runs all ok.

## Results (medians over6 seeds)

| Arm | A pass | A mean | B pass | B mean | C pass | C mean | All-3 pass | Combined | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| REPLAY_FIXED_W28 (reference) | 6/6 | 0.00074459 | 0/6 | 0.46491 | 6/6 | 0.00080903 | 0/6 | 0.15581 | 34.2 |
| RATIO_2_1_W28 | 6/6 | 0.00051222 | 6/6 | 0.0011342 | 6/6 | 0.0010313 | 6/6 | 0.0010045 | 54.1 |
| RATIO_2_1_W56 | 6/6 | **0.0003083** | 6/6 | **0.0005155** | 6/6 | **0.00046741** | 6/6 | **0.00041927** | 76.9 |
| JOINT_BALANCED_W28 | 6/6 | 0.00082228 | 6/6 | 0.00086242 | 6/6 | 0.0011948 | 6/6 | 0.0010438 | 39.3 |

- Criteria vs reference: RATIO_2_1_W28 and W56 meet all three (SUPPORTED); JOINT fails only the TaskA-median part of old-task retention. any_supported true → overall SUPPORTED.
- Multivariate diagnostics: rho .346, R² −.209 → NOT_SUPPORTED exploratory.
- **Interpretation:** the v4 criterion question resolved: under the preregistered pass-count rule, doubled A replay is a supported schedule on six seeds, and width56 is substantially better. The reference never learns the intermediate task while ratio arms keep all three gates on every seed - the most consistent cumulative-acquisition result in the series, still a 3-task synthetic proxy. Final-feature multivariate still does not predict seed error variance. Broad H06/R05/R12/H16/final targets NOT_VERIFIED.
- **Next hypotheses:** symmetric ratio grid {1:0,1:1,2:1,4:1} at widths 28/56 with 6+ seeds; per-seed TaskB gate analysis; combine with joint budget; four-task extension; capacity-vs-representation test of the width effect.

## Verification and artifacts

- Independent verifier `src/h06g8_verify_v6.py`: **PASS 6/6** (`experiments/h06_pa_pertask_v5/verification.json`):10 pre-run text hashes + dataset SHA256 `eb5cbb456244859084f0aa3836327dd70c1bc16320e909878b1cc5077025b13a`; archive49 files/880,321 bytes full hashes;24-run grid all ok; full replay all24 with per-arm width matches recorded values max diff0; summary, criteria, multivariate, verdicts and ledger(24 new,prior3029,cumulative3053) recomputed.
- Code: `src/h06g8_freeze.py`, `src/h06g8_runner.py`, `src/h06g8_runner_v2.py`, `src/h06g8_runner_v3.py`, `src/h06g8_runner_v4.py`, `src/h06g8_archive_manifest.py`, `src/h06g8_verify.py`, `src/h06g8_verify_v2.py`..`_v6.py`, reused frozen `src/h16_sync_model.py`/`src/model_kernel_v1.py`; config `configs/h06_pa_pertask_v5.json`; prereg `preregistration/H06_PA_PERTASK_V5.md`; experiment `experiments/h06_pa_pertask_v5/`; external archive `~/ARC_Library/ARC_AOS_h06_pa_pertask_v5`.
- Limits: synthetic shared-basis three-task quadratic proxy, plain torch core width28/56 horizon6, Phase1 2,000 + 2×10 blocks×200 =6,000 updates, 4 arms×6 fresh seeds, 9 parallel CPU workers, probe-state MDP; gate evaluated at block starts only; verifier replays evaluation episodes and closed-loop decisions; stored-data replay assumed free; multivariate analysis n=24 with 5 features is exploratory; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
