# H16/R18 synchronization mechanism v6 (order-easy task, target-phase locking) — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H16_SYNC_COUPLED_V6.md`; experiment: `../experiments/h16_sync_coupled_v6/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall NOT_SUPPORTED (sync-specific/overall labels carry a V5 suffix from the template; per-arm labels are `H16V6_*`; documented erratum); all four non-baseline arms NOT_SUPPORTED. Independent verifier v2 PASS6/6 full replay max diff0; new attempts15; cumulative ledger2,582.

Fresh data seed2026129800, model seeds2026129801–9803. TaskA order-easy targets `[0.5u, 0.5v, 0.25(u+v)]` at read steps2/4/6 (time-dependent but simple); TaskB static quadratic mixer. A→B Phase1 2,500 + Phase2 2,500 updates, torch core width14/horizon6, sync θ∈R⁴ 130 params, arms BASELINE/SYNC_ALWAYS/SYNC_TARGET_LOCK/AUX_SAME_CAPACITY/SYNC_PHASE_BROKEN, batch32 lr.001 clip1 CPU single thread/run6 workers.15 runs all ok, no failures.

## Results (medians over3 seeds)

| Arm (params) | A pass | B pass | A mean | B mean | Combined | Overlap | Jaccard | Order | Target err | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BASELINE (196) | 0/3 | 3/3 | **1.33375** | **0.00182531** | **0.66779** | 0.6003 | 0.333 | — | — | 56.70 |
| SYNC_ALWAYS (326) | 0/3 | 3/3 | 2.70512 | 0.00252155 | 1.35382 | 0.4621 | 0.333 | 0.7972 | 0.5363 | 90.64 |
| SYNC_TARGET_LOCK (326) | 0/3 | 3/3 | 4.25322 | 0.00443031 | 2.12858 | 0.5378 | 0.333 | 0.3244 | **0.2861** | 96.47 |
| AUX_SAME_CAPACITY (326) | 0/3 | 2/3 | 5.35769 | 0.00405922 | 2.68088 | 0.5409 | 0.333 | — | — | 70.13 |
| SYNC_PHASE_BROKEN (326) | 0/3 | 3/3 | 2.72062 | 0.00137096 | 1.36137 | 0.4849 | 0.333 | 0.8118 | 0.5447 | 87.30 |

- Criteria vs BASELINE: retention false all (A worse, pass equal0); acquisition false all except PHASE_BROKEN; composite false all → all NOT_SUPPORTED; sync-specific NOT_SUPPORTED.
- **Order-easy task still unlearned** by every arm (A 0/3; baseline median 1.33375>1): the width14/fixed-readout core cannot fit even simple per-step-varying linear targets in 2,500 updates, so sync studies on time-dependent tasks remain limited by core capability, not sync.
- **Target-phase lock** lowers clock error (.2861 vs .5363/.5447) but lowers order (.3244) and gives no task gain; consistent with v5.
- **Erratum:** sync-specific/overall verdict strings retain the V5 suffix from the template (`verdict_label_erratum.txt`); per-arm labels correct; semantics NOT_SUPPORTED. **Preserved failures:** manifest written under v5 filename (`attempt1_freeze_manifest_error.txt`, renamed unchanged); runner referenced v5 dataset filename and stopped before records (`attempt2_runner_error.txt`, v2 fixed filename only).
- Toy proxy only; broad H16/R18/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h16v6_verify_v2.py`: **PASS 6/6** (`experiments/h16_sync_coupled_v6/verification.json`):10 pre-run text hashes + dataset SHA256 `fdad25856a80c8a6c6314d1a7984d4d84205f2f3f2b019b019f9d66d92b72ab8`; archive31 files/413,206 bytes full hashes;15-run grid all ok; full two-phase replay all15 matches state dicts/metrics/diagnostics max diff0; params, summary, criteria, verdicts, ledger(15 new,prior2552,cumulative2567) recomputed.
- Code: `src/h16v6_freeze.py`, `src/h16v6_runner.py`, `src/h16v6_runner_v2.py`, `src/h16v6_archive_manifest.py`, `src/h16v6_verify.py`, `src/h16v6_verify_v2.py`, reused frozen `src/h16_sync_model.py`/`src/h16_sync_model_v5.py`/`src/h10_arc_jepa_v2_model.py`; config `configs/h16_sync_coupled_v6.json`; prereg `preregistration/H16_SYNC_COUPLED_V6.md`; experiment `experiments/h16_sync_coupled_v6/`; external archive `~/ARC_Library/ARC_AOS_h16_sync_coupled_v6`.
- Limits: synthetic shared-basis order-easy/static two-task proxy, torch core width14 horizon6, one 4-phase 130-param oscillator, one 130-param aux MLP, 5 arms×3 fresh seeds, 5,000 sequential updates, 6 parallel CPU workers; single-neuron ablation, boundary knockout and phase proxies only; verifier replays full training trajectories; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
