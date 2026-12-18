# H16/R18 synchronization on top of experience replay v8 — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H16_SYNC_REPLAY_V8.md`; experiment: `../experiments/h16_sync_replay_v8/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H16_SYNC_REPLAY_V8_NOT_SUPPORTED`** and **`H16_SYNC_REPLAY_SPECIFIC_EFFECT_V8_NOT_SUPPORTED`** under the frozen rule. Replay strongly mitigates v7's catastrophic forgetting (A 2.99552→0.0143373), and target-locked sync on top of replay gives the best joint profile (A 0.00579071 with 1/3 A-gate pass, B 3/3, forgetting factor 98 vs 34,036), but two control arms were miswired (AUX_REPLAY=REPLAY_ONLY; SYNC_BROKEN_REPLAY=SYNC_REPLAY by exact metrics), so specificity is unresolved. Independent verifier v2 PASS6/6 full replay max diff0; new attempts18; cumulative ledger2,615.

Fresh data seed2026130000, model seeds2026130001–0003. TaskA order-easy, TaskB static quadratic mixer. Phase1 A 3,000 updates, evaluate A, Phase2 B 2,500 updates with TaskA replay (0.5 loss mix) for replay arms. Torch core width14/horizon6, sync θ∈R⁴ 130 params, aux130, batch32 lr.001 clip1 CPU single thread/run6 workers.18 runs all ok.

## Results (medians over3 seeds)

| Arm | P1 A pass | Final A pass | A mean | Final B pass | B mean | Combined | Forgetting | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BASELINE | 3/3 | 0/3 | 2.99552 | 3/3 | 0.00285385 | 1.49866 | 34,036 | 61.95 |
| REPLAY_ONLY (reference) | 3/3 | 0/3 | 0.0143373 | 0/3 | 0.0183504 | 0.0167720 | 322 | 85.61 |
| SYNC_REPLAY | 3/3 | 0/3 | 0.0124208 | 1/3 | 0.00574881 | 0.0090848 | 159 | 112.30 |
| SYNC_TARGET_LOCK_REPLAY | 3/3 | **1/3** | **0.00579071** | 3/3 | 0.00453080 | **0.00516075** | **98** | 116.97 |
| AUX_REPLAY (miswired) | 3/3 | 0/3 | 0.0143373 | 0/3 | 0.0183504 | 0.0167720 | 322 | 80.98 |
| SYNC_BROKEN_REPLAY (miswired) | 3/3 | 0/3 | 0.0124208 | 1/3 | 0.00574881 | 0.0090848 | 159 | 109.97 |

- Criteria vs REPLAY_ONLY (all require Phase1 A learned): SYNC_REPLAY and SYNC_TARGET_LOCK_REPLAY meet retention+acquisition+composite → SUPPORTED; AUX_REPLAY fails retention; SYNC_BROKEN_REPLAY meets all (because it is literally SYNC_REPLAY). Sync-specific requires the two controls NOT supported → NOT_SUPPORTED; overall NOT_SUPPORTED.
- **Control wiring failures preserved** (`attempt1_control_wiring_error.txt`): v7 arm-name checks remained, so aux and broken-phase controls were never applied; exact per-seed equality with REPLAY_ONLY/SYNC_REPLAY confirms it. Specificity remains OPEN, not resolved.
- **Verifier failure preserved** (`attempt2_verify_error.txt`): frozen v1 verifier kept the v7 `len(runs)==15` literal; v2 fixed only that and passed.
- **Behavior:** replay trades B for A; target-lock sync on replay gives best A+B joint and lowest forgetting (98), but no arm passes A on all seeds or both tasks on all seeds. Toy proxy only; broad H16/R18/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h16v8_verify_v3.py`: **PASS 6/6** (`experiments/h16_sync_replay_v8/verification.json`):10 pre-run text hashes + dataset SHA256 `38993ce02cb55597222279a253cc05036bf2b5e1aefbf35b4082d73352a468b3`; archive37 files/447,057 bytes full hashes;18-run grid all ok; full replay all18 including replay minibatches matches state dicts/metrics/diagnostics max diff0; params, summary, criteria, verdicts, ledger(18 new,prior2597,cumulative2615) recomputed. The verifier mirrors the runner's arm wiring, so it checks consistency, not intended control semantics.
- Code: `src/h16v8_freeze.py`, `src/h16v8_runner.py`, `src/h16v8_archive_manifest.py`, `src/h16v8_verify.py`, `src/h16v8_verify_v3.py`, reused frozen `src/h16_sync_model.py`/`src/h16_sync_model_v5.py`/`src/h10_arc_jepa_v2_model.py`; config `configs/h16_sync_replay_v8.json`; prereg `preregistration/H16_SYNC_REPLAY_V8.md`; experiment `experiments/h16_sync_replay_v8/`; external archive `~/ARC_Library/ARC_AOS_h16_sync_replay_v8`.
- Limits: synthetic shared-basis order-easy/static two-task proxy, torch core width14 horizon6, one 4-phase 130-param oscillator, one 130-param aux MLP, fixed replay count1 in Phase2, 6 arms×3 fresh seeds, 5,500 sequential updates, 6 parallel CPU workers; single-neuron ablation, boundary knockout and phase proxies only; verifier replays full training trajectories; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
