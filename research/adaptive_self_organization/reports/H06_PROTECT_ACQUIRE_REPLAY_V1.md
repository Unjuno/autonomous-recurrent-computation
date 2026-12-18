# H06/R05/R12 protect/acquire alternating replay with a loss floor v1 — result report

Date: 2026-12-19 (Asia/Tokyo). Prereg: `../preregistration/H06_PROTECT_ACQUIRE_REPLAY_V1.md`; experiment: `../experiments/h06_protect_acquire_replay_v1/README.md`; theory: `../notes/FIRST_PRINCIPLES_2026_12_18.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall NOT_SUPPORTED (`H06_PROTECT_ACQUIRE_NONE_SUPPORTED`; overall label inherited as `H06_GATE_TRIGGERED_REPLAY_V2_NOT_SUPPORTED` - documented label erratum; per-arm labels are `H06G4_*`). All closed-loop schedules (gate .01, strict alternation, protect-with-floor) improved TaskB and combined medians vs fixed replay (FLOOR .32224, GATE .31319, ALT .40118 vs .63587) but none retained TaskA (FLOOR best .0039679 with 2/3 passes vs reference .0026735 with 3/3) and gates lost TaskC passes; TaskB was never retained (0/3, .93–1.90). Independent verifier PASS6/6 full replay incl closed-loop decisions max diff0; new attempts12; cumulative ledger2,975.

Fresh data seed2026132400, model seeds2026132401–2403. Three quadratic tasks A→B→C, Phase1 A 2,000 plain then B, C at 10 blocks×200 each; block replay 0/1 over old tasks round-robin; fixed always, gate .01, alternate blocks, floor controller (enter protect at ≤ .01, leave above .02). Plain core width14/horizon6 (196-param W; kernel metrics c=0), lr.001, batch32, clip1, gate .01, CPU single thread/run9 workers.12 runs all ok.

## Results (medians over3 seeds)

| Arm | A pass | A mean | B pass | B mean | C pass | C mean | All-3 | Combined | Replay-on fraction | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| REPLAY_FIXED (reference) | 3/3 | **0.0026735** | 0/3 | 1.9004 | 3/3 | **0.0023476** | 0 | 0.63587 | 1.00 | 26.3 |
| GATE_T001 | 1/3 | 0.0067801 | 0/3 | 0.92686 | 2/3 | 0.0031038 | 0 | **0.31319** | 0.50 | 21.3 |
| ALT_REPLAY | 1/3 | 0.0054907 | 0/3 | 1.1919 | 1/3 | 0.0061763 | 0 | 0.40118 | 0.50 | 21.5 |
| FLOOR_REPLAY | 2/3 | 0.0039679 | 0/3 | **0.95844** | 2/3 | 0.0043186 | 0 | 0.32224 | 0.53 | 20.8 |

- Criteria vs REPLAY_FIXED: old-task retention false for all gate arms (A worse, fewer passes); acquisition false for all (C pass lower); composite true for all; no arm all three → all NOT_SUPPORTED; any_supported false → NOT_SUPPORTED.
- **Interpretation:** deferring replay shifts quality to B/C and lowers combined error but sacrifices A, and TaskB is never retained; neither alternation nor floor hysteresis recovers retention on three tasks. With v26/v27 the gate-triggered mechanism helps only in the specific two-task setting. Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h06g4_verify.py`: **PASS 6/6** (`experiments/h06_protect_acquire_replay_v1/verification.json`):10 pre-run text hashes + dataset SHA256 `5d4607dc733c175ba663447b460ea57f016a62168b6e22e963a5c999c536c4df`; archive25 files/537,854 bytes full hashes;12-run grid all ok; full replay incl closed-loop decisions matches replay counts, traces, checkpoints, metrics, combined, all-three and diagnostics max diff0; summary, criteria, verdicts and ledger(12 new,prior2963,cumulative2975) recomputed.
- Code: `src/h06g4_freeze.py`, `src/h06g4_runner.py`, `src/h06g4_archive_manifest.py`, `src/h06g4_verify.py`, reused frozen `src/h16_sync_model.py`/`src/model_kernel_v1.py`; config `configs/h06_protect_acquire_replay_v1.json`; prereg `preregistration/H06_PROTECT_ACQUIRE_REPLAY_V1.md`; experiment `experiments/h06_protect_acquire_replay_v1/`; external archive `~/ARC_Library/ARC_AOS_h06_protect_acquire_replay_v1`.
- Limits: synthetic shared-basis three-task quadratic proxy, plain torch core width14 horizon6 196-param W (kernel metrics with c=0), Phase1 2,000 + 2×10 blocks×200 =6,000 updates, 4 arms×3 fresh seeds, 9 parallel CPU workers, probe-state MDP; gate/floor evaluated at block starts only; verifier replays evaluation episodes and closed-loop decisions; stored-data replay assumed free; single-neuron ablation/boundary and one-point gradient diagnostics only; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
