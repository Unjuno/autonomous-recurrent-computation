# H16/R18 synchronization mechanism v4 (periodic temporal task) — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H16_SYNC_COUPLED_V4.md`; experiment: `../experiments/h16_sync_coupled_v4/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H16_SYNC_COUPLING_V4_NOT_SUPPORTED`** and **`H16_SYNC_SPECIFIC_EFFECT_V4_NOT_SUPPORTED`**; all five non-baseline arms NOT_SUPPORTED. Independent verifier PASS6/6 full replay max diff0; new attempts18; cumulative ledger2,552.

Fresh data seed2026129600, model seeds2026129601–9603. TaskA periodic `g_s(u,v)=.5·sin(πs/3+πu)·cos(πs/6+πv)` at read steps s=2/4/6; TaskB static quadratic mixer. A→B sequential Phase1 2,500 + Phase2 2,500 updates, ARC-style torch core width14/horizon6, sync oscillator θ∈R⁴ 130 params, arms BASELINE/SYNC_ALWAYS/SYNC_LOCK_LOSS/SYNC_WHEN_NEEDED/AUX_SAME_CAPACITY/SYNC_PHASE_BROKEN, batch32 lr.001 clip1 CPU single thread per run6 workers.18 runs all ok, no failures.

## Results (medians over3 seeds)

| Arm (params) | A pass | B pass | A mean | B mean | Combined | Overlap | Jaccard | Order | Lock err | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BASELINE (196) | 0/3 | 2/3 | **2.99198** | 0.00800118 | **1.49903** | 0.5364 | 0.600 | — | — | 56.70 |
| SYNC_ALWAYS (326) | 0/3 | 2/3 | 8.55916 | **0.00373153** | 4.28145 | 0.6866 | 0.333 | 0.8192 | 0.6171 | 91.75 |
| SYNC_LOCK_LOSS (326) | 0/3 | 2/3 | 6.43355 | 0.00461896 | 3.21908 | 0.5672 | 0.333 | **1.0** | **1.84e-05** | 102.47 |
| SYNC_WHEN_NEEDED (326) | 0/3 | 2/3 | 3.69274 | 0.00602043 | 1.84938 | 0.4664 | 0.143 | 0.8624 | 0.5392 | 71.31 |
| AUX_SAME_CAPACITY (326) | 0/3 | 2/3 | 5.74456 | 0.00787466 | 2.88374 | 0.4464 | 0.143 | — | — | 72.61 |
| SYNC_PHASE_BROKEN (326) | 0/3 | **3/3** | 4.58429 | 0.00443579 | 2.29436 | 0.6787 | 0.600 | 0.8774 | 0.6238 | 93.19 |

- Criteria vs BASELINE: retention_improved false all (A medians worse, passes equal0); acquisition_preserved true all (B medians lower); composite false all (combined worse) → all NOT_SUPPORTED. Sync-specific → NOT_SUPPORTED; overall `H16_SYNC_COUPLING_V4_NOT_SUPPORTED`.
- **Mechanistic replication:** LOCK_LOSS reached order1.0/lock error1.8e-5 vs .47–.62 elsewhere incl broken, confirming v3's locking result on a different task; still no behavioral gain.
- **Periodic task not learned by any arm** (A 0/3; normalized NMSE≫1 worse than zero prediction): width14/horizon6/5,000 updates insufficient for this time-dependent target, so retention comparison is dominated by an unlearned task, not forgetting of a learned one. Static B mostly preserved/improved in median.
- **Interpretation:** synchronization, even perfectly locked, does not help a genuinely periodic target in this proxy and can hurt; no evidence for phase carrying useful information here. Toy proxy only; broad H16/R18/final targets NOT_VERIFIED.
- **Next hypotheses:** easier preregistered periodic task (lower frequency/larger gate), target-phase locking, per-step clock input, multi-timescale bank, alternating optimization, and requiring baseline to learn A first.

## Verification and artifacts

- Independent verifier `src/h16v4_verify.py`: **PASS 6/6** (`experiments/h16_sync_coupled_v4/verification.json`):10 pre-run text hashes + dataset SHA256 `0e080474b6e1f23a310652f5dc662ddf5baeb1d7405b4d1c7cb9f8b6830d515a`; archive37 files/436,029 bytes full hashes;18-run grid all ok; full two-phase replay all18 matches state dicts/metrics/diagnostics max diff0; params, summary, criteria, verdicts, ledger(18 new,prior2534,cumulative2552) recomputed.
- Code: `src/h16v4_freeze.py`, `src/h16v4_runner.py`, `src/h16v4_archive_manifest.py`, `src/h16v4_verify.py`, reused frozen `src/h16_sync_model.py`/`src/h16_sync_model_v3.py`/`src/h10_arc_jepa_v2_model.py`; config `configs/h16_sync_coupled_v4.json`; prereg `preregistration/H16_SYNC_COUPLED_V4.md`; experiment `experiments/h16_sync_coupled_v4/`; external archive `~/ARC_Library/ARC_AOS_h16_sync_coupled_v4`.
- Limits: synthetic shared-basis periodic/static two-task proxy, torch core width14 horizon6, one 4-phase 130-param oscillator, one 130-param aux MLP, 6 arms×3 fresh seeds, 5,000 sequential updates, 6 parallel CPU workers; single-neuron ablation, boundary knockout and phase order/coupling proxies only; verifier replays full training trajectories; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
