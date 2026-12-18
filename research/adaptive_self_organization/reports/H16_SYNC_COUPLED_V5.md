# H16/R18 synchronization mechanism v5 (easier periodic task, target-phase locking) — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H16_SYNC_COUPLED_V5.md`; experiment: `../experiments/h16_sync_coupled_v5/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H16_SYNC_COUPLING_V5_NOT_SUPPORTED`** and **`H16_SYNC_SPECIFIC_EFFECT_V5_NOT_SUPPORTED`**; all four non-baseline arms NOT_SUPPORTED. Independent verifier PASS6/6 full replay max diff0; new attempts15; cumulative ledger2,567.

Fresh data seed2026129700, model seeds2026129701–9703. TaskA easy periodic `g_s(u,v)=.5u cos(πs/6)+.5v sin(πs/6)` at read steps2/4/6 (time-dependent, linear in inputs); TaskB static quadratic mixer. A→B Phase1 2,500 + Phase2 2,500 updates, torch core width14/horizon6, sync θ∈R⁴ 130 params, arms BASELINE/SYNC_ALWAYS/SYNC_TARGET_LOCK/AUX_SAME_CAPACITY/SYNC_PHASE_BROKEN, batch32 lr.001 clip1, CPU single thread/run6 workers.15 runs all ok, no failures.

## Results (medians over3 seeds)

| Arm (params) | A pass | B pass | A mean | B mean | Combined | Overlap | Jaccard | Order | Target err | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BASELINE (196) | 0/3 | 3/3 | **1.71225** | **0.00222400** | **0.85758** | 0.3946 | 0.333 | — | — | 56.03 |
| SYNC_ALWAYS (326) | 0/3 | 2/3 | 3.54458 | 0.00068406 | 1.77530 | 0.4477 | 0.143 | 0.9115 | 0.5846 | 90.56 |
| SYNC_TARGET_LOCK (326) | 0/3 | 1/3 | 4.35108 | 0.00669018 | 2.17725 | 0.5012 | 0.333 | 0.3926 | **0.2808** | 97.84 |
| AUX_SAME_CAPACITY (326) | 0/3 | 2/3 | 2.65692 | 0.00216479 | 1.32920 | 0.5161 | 0.143 | — | — | 71.34 |
| SYNC_PHASE_BROKEN (326) | 0/3 | 2/3 | 3.80572 | 0.00071592 | 1.90684 | 0.4819 | 0.333 | 0.9068 | 0.5789 | 91.77 |

- Criteria vs BASELINE: retention false all (A medians worse; A pass equal0); acquisition false all (B pass1–2 < baseline3); composite false all → all NOT_SUPPORTED; sync-specific (TARGET_LOCK supported, controls not) → NOT_SUPPORTED; overall `H16_SYNC_COUPLING_V5_NOT_SUPPORTED`.
- **Target-phase lock** lowered ideal-clock phase error (.2808 vs .5846/.5789) showing the penalty acts toward the clock, but order fell to .3926 and TaskB pass to1/3; no task benefit.
- **Periodic task still unlearned** by every arm (A 0/3; normalized NMSE>1), even though easier than v4 (1.42–7.39 vs 2.99–8.56): this task family remains beyond the bounded width14/horizon6/5,000-update setup, so A comparisons are dominated by an unlearned task.
- **Interpretation:** synchronization with explicit clock locking does not help this proxy; next hypotheses are a much easier periodic target or longer training, per-step clock input, lock+event combination, multi-timescale bank, and alternating sync/core optimization. Toy proxy only; broad H16/R18/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h16v5_verify.py`: **PASS 6/6** (`experiments/h16_sync_coupled_v5/verification.json`):10 pre-run text hashes + dataset SHA256 `25b0eae1f3867863ddea15a88cce613bebd8ec361cb34a50d0a282cc87e16c29`; archive31 files/413,628 bytes full hashes;15-run grid all ok; full two-phase replay all15 matches state dicts/metrics/diagnostics max diff0; params, summary, criteria, verdicts, ledger(15 new,prior2552,cumulative2567) recomputed.
- Code: `src/h16_sync_model_v5.py`, `src/h16v5_freeze.py`, `src/h16v5_runner.py`, `src/h16v5_archive_manifest.py`, `src/h16v5_verify.py`, reused frozen `src/h16_sync_model.py`/`src/h10_arc_jepa_v2_model.py`; config `configs/h16_sync_coupled_v5.json`; prereg `preregistration/H16_SYNC_COUPLED_V5.md`; experiment `experiments/h16_sync_coupled_v5/`; external archive `~/ARC_Library/ARC_AOS_h16_sync_coupled_v5`.
- Limits: synthetic shared-basis periodic-easy/static two-task proxy, torch core width14 horizon6, one 4-phase 130-param oscillator, one 130-param aux MLP, 5 arms×3 fresh seeds, 5,000 sequential updates, 6 parallel CPU workers; single-neuron ablation, boundary knockout and phase proxies only; verifier replays full training trajectories; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
