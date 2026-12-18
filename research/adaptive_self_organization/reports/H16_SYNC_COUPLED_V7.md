# H16/R18 synchronization mechanism v7 (post-Phase1 learnability separation) — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H16_SYNC_COUPLED_V7.md`; experiment: `../experiments/h16_sync_coupled_v7/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H16_SYNC_COUPLING_V7_NOT_SUPPORTED`** and **`H16_SYNC_SPECIFIC_EFFECT_V7_NOT_SUPPORTED`**. Decisive diagnostic: order-easy TaskA is learnable (Phase1-end gate 3/3 all arms, medians 6.0e-5–3.0e-4) and then catastrophically forgotten after TaskB (forgetting factor 22,617–55,980×; final A 0/3 all arms). Only the phase-broken control met the relative criteria (`H16V7_SYNC_PHASE_BROKEN_SUPPORTED`), so no sync-specific effect. Independent verifier PASS6/6 full replay max diff0; new attempts15; cumulative ledger2,597.

Fresh data seed2026129900, model seeds2026129901–9903. TaskA order-easy `[0.5u,0.5v,0.25(u+v)]` at steps2/4/6; TaskB static quadratic mixer. Phase1 A 3,000 updates → evaluate A → Phase2 B 2,500 updates. Torch core width14/horizon6, sync θ∈R⁴ 130 params, arms BASELINE/SYNC_ALWAYS/SYNC_TARGET_LOCK/AUX_SAME_CAPACITY/SYNC_PHASE_BROKEN, batch32 lr.001 clip1 CPU single thread/run6 workers.15 runs all ok, no failures.

## Results (medians over3 seeds)

| Arm (params) | P1 A pass | P1 A mean | Final A pass | Final A mean | Final B pass | Final B mean | Combined | Forgetting | Overlap | Order | Target err | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BASELINE (196) | **3/3** | 6.045e-05 | 0/3 | 1.90927 | 3/3 | 0.00265090 | 0.95596 | 27,717 | 0.657 | — | — | 60.88 |
| SYNC_ALWAYS (326) | **3/3** | 6.864e-05 | 0/3 | 2.50669 | 3/3 | 0.00110501 | 1.25383 | 36,521 | 0.519 | 0.818 | 0.549 | 98.23 |
| SYNC_TARGET_LOCK (326) | **3/3** | 3.019e-04 | 0/3 | 4.75602 | 3/3 | 0.00194499 | 2.37931 | 22,617 | 0.358 | 0.472 | **0.251** | 105.42 |
| AUX_SAME_CAPACITY (326) | **3/3** | 1.273e-04 | 0/3 | 7.12658 | 2/3 | 0.00488110 | 3.56383 | 55,980 | 0.323 | — | — | 75.33 |
| SYNC_PHASE_BROKEN (326) | **3/3** | 7.306e-05 | 0/3 | 1.83228 | 3/3 | 0.00103175 | 0.91666 | 27,342 | 0.667 | 0.807 | 0.550 | 95.48 |

- **Learnability resolved:** post-Phase1 A passes 3/3 in every arm → the time-dependent task family is within the core's capacity; v4–v6 final-only numbers conflated learning with forgetting.
- **Forgetting is catastrophic:** final A 0/3 all arms, 22.6k–56.0k× worse than just after Phase1; no sync variant mitigates it.
- **Criteria vs BASELINE** (all require phase1_A_learned true, which holds): retention (A median<, pass≥), acquisition (B median≤, pass≥), composite (both-pass≥, combined<). Only PHASE_BROKEN meets all3 → SUPPORTED; ALWAYS (A 2.5067), TARGET_LOCK (A 4.7560), AUX (A 7.1266, B 2/3) NOT_SUPPORTED. Sync-specific (TARGET_LOCK supported and controls not) → NOT_SUPPORTED; overall NOT_SUPPORTED.
- **Interpretation:** the lone supported arm is the phase-broken control, so the marginal relative differences are not attributable to coherent synchronization; target lock reduces clock error further (.251) but worsens order (.472) and A (4.756). The dominant, reproducible phenomenon is forgetting of a learned time-dependent task. Toy proxy only; broad H16/R18 NOT_VERIFIED.
- **Next hypotheses:** combine sync with replay (the only mechanism in this series that restored old-task gates), EWC-style consolidation with phase-modulated terms, alternating sync/core optimization, and test whether phase-locking metrics predict per-seed forgetting.

## Verification and artifacts

- Independent verifier `src/h16v7_verify.py`: **PASS 6/6** (`experiments/h16_sync_coupled_v7/verification.json`):10 pre-run text hashes + dataset SHA256 `ef55a30630535d97daf494e7d7d29ae9c555cd2ed3d2dce0ea4dcb6ffeb5a0b6`; archive31 files/419,204 bytes full hashes;15-run grid all ok; full two-phase replay all15 including post-Phase1 evaluation matches state dicts/metrics/diagnostics max diff0; params, summary, criteria, verdicts, ledger(15 new,prior2582,cumulative2597) recomputed.
- Code: `src/h16v7_freeze.py`, `src/h16v7_runner.py`, `src/h16v7_archive_manifest.py`, `src/h16v7_verify.py`, reused frozen `src/h16_sync_model.py`/`src/h16_sync_model_v5.py`/`src/h10_arc_jepa_v2_model.py`; config `configs/h16_sync_coupled_v7.json`; prereg `preregistration/H16_SYNC_COUPLED_V7.md`; experiment `experiments/h16_sync_coupled_v7/`; external archive `~/ARC_Library/ARC_AOS_h16_sync_coupled_v7`.
- Preserved failure: first freeze run used inherited v6 path strings and wrote strays into v6 dirs; strays removed and documented in `attempt1_freeze_path_error.txt`; no v7 run existed at that point.
- Limits: synthetic shared-basis order-easy/static two-task proxy, torch core width14 horizon6, one 4-phase 130-param oscillator, one 130-param aux MLP, 5 arms×3 fresh seeds, 5,500 sequential updates, 6 parallel CPU workers; single-neuron ablation, boundary knockout and phase proxies only; verifier replays full training trajectories; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
