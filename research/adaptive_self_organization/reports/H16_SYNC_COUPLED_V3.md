# H16/R18 synchronization mechanism v3 (phase-locking loss, event-triggered engagement) — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H16_SYNC_COUPLED_V3.md`; experiment: `../experiments/h16_sync_coupled_v3/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H16_SYNC_COUPLING_V3_NOT_SUPPORTED`** and **`H16_SYNC_SPECIFIC_EFFECT_V3_NOT_SUPPORTED`**; all five non-baseline arms NOT_SUPPORTED. Independent verifier PASS6/6 full replay max diff0; new attempts18; cumulative ledger2,534.

Fresh data seed2026129500, model seeds2026129501–9503. Two-task sequential protocol Phase1 A2,500 + Phase2 B2,500 updates (Phase2 10 blocks×250), ARC-style torch core width14/horizon6 fixed readout, batch32 lr.001 clip1, CPU single thread per run6 workers. Arms: BASELINE, SYNC_WHEN_NEEDED_K4, SYNC_LOCK_LOSS (lock penalty0.1·mean sin²(obs−θ)), SYNC_EVENT_TRIGGERED (sync per block iff first or probe J>1.05×best; probe sync-off; eval follows last decision), AUX_SAME_CAPACITY(130), SYNC_PHASE_BROKEN(130). Sync oscillator θ∈R⁴,130 params.18 runs all ok, no failures.

## Results (medians over3 seeds)

| Arm (params) | A pass | B pass | A mean | B mean | Combined | Overlap | Jaccard | Order | Lock err | Event frac | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BASELINE (196) | 0/3 | 3/3 | 3.90213 | 0.00169184 | 1.95178 | 0.4872 | 0.333 | — | — | — | 54.33 |
| SYNC_WHEN_NEEDED_K4 (326) | 0/3 | 3/3 | 4.18259 | 0.00250237 | 2.09202 | 0.7118 | 0.333 | 0.9440 | 0.4815 | — | 72.58 |
| SYNC_LOCK_LOSS (326) | 0/3 | 3/3 | 4.53925 | 0.00236275 | 2.27038 | 0.6777 | 0.333 | **0.99965** | **0.00757** | — | 78.20 |
| SYNC_EVENT_TRIGGERED (326) | 0/3 | 3/3 | **3.62104** | 0.00169384 | **1.81114** | 0.5885 | 0.333 | 0.9459 | 0.4986 | 0.8/0.7/0.9 | 66.59 |
| AUX_SAME_CAPACITY (326) | 0/3 | 3/3 | **3.50193** | 0.00266173 | **1.75198** | 0.6347 | 0.600 | — | — | — | 71.58 |
| SYNC_PHASE_BROKEN (326) | 0/3 | 3/3 | 4.22777 | 0.00254926 | 2.11460 | 0.7111 | 0.333 | 0.9546 | 0.4735 | — | 73.30 |

- Criteria vs BASELINE (retention A median< & pass≥; acquisition B median≤ & pass≥; composite both-pass≥ & combined<; all required): SYNC_LOCK_LOSS all false (A 4.5392>3.9021; B .0023628>.0016918; combined 2.2704>1.9518) → NOT_SUPPORTED; EVENT retention true/composite true but acquisition false (.00169384>.00169184 marginal) → NOT_SUPPORTED; AUX retention true/composite true acquisition false → NOT_SUPPORTED; WHEN_NEEDED and BROKEN all false → NOT_SUPPORTED. Sync-specific (LOCK_LOSS supported, controls not) → NOT_SUPPORTED; overall `H16_SYNC_COUPLING_V3_NOT_SUPPORTED`.
- **Mechanistic positive:** lock loss reduced locking error from ~.48–.56 to **.00757** (order .99965), the first intervention where the diagnostic discriminates real locking from broken observation (broken .4735). But task metrics did not improve (slightly worse than baseline), so actual synchronization did not yield behavioral benefit in this proxy.
- **Event-triggered:** active 70–90% of blocks; best real-sync combined1.8111 and A3.6210, but B median marginally worse than baseline and fails frozen acquisition; aux control shows similar A/combined gains, so capacity is a plausible partial explanation.
- TaskA never passed gate in any arm (absolute retention catastrophic). RL not involved here; user RL direction continues in other studies. Toy proxy only; broad H16/R18/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h16v3_verify.py`: **PASS 6/6** (`experiments/h16_sync_coupled_v3/verification.json`):10 pre-run text hashes + dataset SHA256 `0d5707c031448c6d50d21dbf8cf2a27658f23deb5319730b8649dbe9761946b7`; archive37 files/437,021 bytes full hashes;18-run grid all ok; full replay both phases all18 runs including event decisions and lock-loss updates matches state dicts/metrics/diagnostics max diff0; params, summary, criteria, verdicts, ledger(18 new,prior2516,cumulative2534) recomputed.
- Code: `src/h16_sync_model_v3.py`, `src/h16v3_freeze.py`, `src/h16v3_runner.py`, `src/h16v3_archive_manifest.py`, `src/h16v3_verify.py`, reused frozen `src/h16_sync_model.py`/`src/h10_arc_jepa_v2_model.py`; config `configs/h16_sync_coupled_v3.json`; prereg `preregistration/H16_SYNC_COUPLED_V3.md`; experiment `experiments/h16_sync_coupled_v3/`; external archive `~/ARC_Library/ARC_AOS_h16_sync_coupled_v3`.
- Limits: synthetic shared-basis two-task quadratic proxy, torch core width14 horizon6, one 4-phase 130-param oscillator, one 130-param aux MLP, 6 arms×3 fresh seeds, 5,000 sequential updates, 6 parallel CPU workers; single-neuron ablation, boundary knockout and phase order/coupling proxies only; verifier replays full training trajectories; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
