# H06/R05/R12 per-task replay ratio v6 (symmetric grid) — result report

Date: 2026-12-19 (Asia/Tokyo). Prereg: `../preregistration/H06_PA_PERTASK_V6.md`; experiment: `../experiments/h06_pa_pertask_v6/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H06_PA_PERTASK_V6_SUPPORTED`** (`H06_PA6_ANY_SUPPORTED`), best arm **`RATIO_2_1_W56`**, width effect **`H06_WIDTH_BENEFIT_CAPACITY_CONSISTENT`**. On six fresh seeds, 2:1 and 4:1 at width28 and 2:1 at width56 were SUPPORTED; 1:1 was NOT_SUPPORTED (TaskA median .00074552 > reference .00052508 despite all gates 6/6 and combined .00076891); 1:0 equals the reference by construction. All ratio arms kept all three tasks at gate on every seed (6/6 vs 0/6) while the reference never learned the intermediate task (TaskB 0/6). Multivariate final-feature LOO remains NOT_SUPPORTED (rho .193, R² +.0079). Independent verifier v3 PASS6/6 full replay max diff0; new attempts36; cumulative ledger3,089.

Fresh data seed2026132900, model seeds2026132901–2906. Three quadratic tasks A→B→C at 2,000 updates each (10 blocks×200); per-arm width 28/56 applied from run start; ratio A:B draws A×a (Phase2) and A×a,B×b (Phase3) averaged. lr.001, batch32, clip1, gate .01, CPU single thread/run9 workers. 36 runs all ok.

## Results (medians over6 seeds)

| Arm | A pass | A mean | B pass | B mean | C pass | C mean | All-3 pass | Combined | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| REPLAY_FIXED_W28 (reference) | 6/6 | 0.00052508 | 0/6 | 0.51497 | 6/6 | 0.00067993 | 0/6 | 0.17215 | 33.2 |
| RATIO_1_0_W28 | 6/6 | 0.00052508 | 0/6 | 0.51497 | 6/6 | 0.00067993 | 0/6 | 0.17215 | 32.3 |
| RATIO_1_1_W28 | 6/6 | 0.00074552 | 6/6 | 0.0009273 | 6/6 | 0.0008049 | 6/6 | 0.00076891 | 37.3 |
| RATIO_2_1_W28 | 6/6 | 0.00044933 | 6/6 | 0.0011012 | 6/6 | 0.0008078 | 6/6 | 0.00077876 | 49.9 |
| RATIO_4_1_W28 | 6/6 | 0.00027693 | 6/6 | 0.0016069 | 6/6 | 0.0014249 | 6/6 | 0.0010853 | 75.1 |
| RATIO_2_1_W56 | 6/6 | 0.00029184 | 6/6 | 0.0005717 | 6/6 | 0.00036794 | 6/6 | **0.00047033** | 71.0 |

- Criteria vs reference: RATIO_2_1_W28, RATIO_4_1_W28, RATIO_2_1_W56 SUPPORTED; RATIO_1_1_W28 fails only the TaskA-median part of retention; RATIO_1_0_W28 equals the reference. any_supported true → overall SUPPORTED.
- Per-seed TaskB gates (`taskB_gate_by_seed`): reference 0/6 in every seed; ratio arms 6/6.
- Width effect: W56 (.00047033) < W28 (.00077876) → capacity-consistent descriptively (W56 has ~4× parameters; not a representation-specific test).
- Multivariate diagnostics: rho .193, R² +.0079 → `H06_MV_DIAGNOSTICS_NOT_SUPPORTED_EXPLORATORY`.
- **Interpretation:** the symmetric grid gives a clear ordering - replay must overweight the older task (2:1 and 4:1 work; 1:1 fails the A-median; 1:0 is plain fixed replay) - and every ratio arm keeps all three gates on all six seeds while the reference never learns the intermediate task. Width56 is best. This is the most complete cumulative-acquisition evidence in the series, still a three-task synthetic proxy with one core family. Broad H06/R05/R12/H16/final targets NOT_VERIFIED.
- **Provenance note:** the v5 `analysis.json` ledger fields were stale template values (12/2963/2975); the authoritative counts are in `HYPOTHESIS_LEDGER.md`/`STATUS.json` (3,053 at v5, 3,089 now).

## Verification and artifacts

- Independent verifier `src/h06g9_verify_v3.py`: **PASS 6/6** (`experiments/h06_pa_pertask_v6/verification.json`):10 pre-run text hashes + dataset SHA256 `dd5b6074cf2aeb6bbb678fe2c30f9d0155d4dea99283ed5804c5f26265defb0e`; archive73 files/1,045,735 bytes full hashes;36-run grid all ok; full replay all36 with per-arm width matches recorded values max diff0; summary, criteria, width/best-ratio verdicts and ledger(36 new,prior3053,cumulative3089) recomputed.
- Code: `src/h06g9_freeze.py`, `src/h06g9_runner.py`, `src/h06g9_archive_manifest.py`, `src/h06g9_verify.py`..`_v3.py`, reused frozen `src/h16_sync_model.py`/`src/model_kernel_v1.py`; config `configs/h06_pa_pertask_v6.json`; prereg `preregistration/H06_PA_PERTASK_V6.md`; experiment `experiments/h06_pa_pertask_v6/`; external archive `~/ARC_Library/ARC_AOS_h06_pa_pertask_v6`.
- Limits: synthetic shared-basis three-task quadratic proxy, plain torch core width28/56 horizon6, Phase1 2,000 + 2×10 blocks×200 =6,000 updates, 6 arms×6 fresh seeds, 9 parallel CPU workers, probe-state MDP; gate evaluated at block starts only; verifier replays evaluation episodes and closed-loop decisions; stored-data replay assumed free; width effect confounds capacity with representation; multivariate analysis is exploratory; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
