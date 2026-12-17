# H16/R18 independent synchronization mechanism coupled to ARC recurrent computation v1 — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H16_SYNC_COUPLED_V1.md`; experiment: `../experiments/h16_sync_coupled_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H16_SYNC_COUPLING_V1_NOT_SUPPORTED`** and **`H16_SYNC_SPECIFIC_EFFECT_NOT_SUPPORTED`**; only `SYNC_WHEN_NEEDED` met all frozen criteria vs BASELINE (`H16_SYNC_WHEN_NEEDED_SUPPORTED`). Independent verifier v2 PASS 6/6 full training replay max diff0; new attempts21; cumulative ledger2,483.

Fresh data seed2026129200, model seeds2026129201–9203. Raw uniform[-1,1]^2 split train2048/probe512/val512/test2048; shared basis `b=[.5u²,.5v²,.5uv]`; fresh TaskA/TaskB mixers; targets at readout steps2/4/6, ARC-style torch core width14/horizon6/fixed readout `(h12−h13)/√2`, task-channel input; Phase1 TaskA2,500 updates then Phase2 TaskB2,500 updates, Adam lr.001 over core+sync/aux params, batch32, clip1, CPU single thread per run6 workers.

**Sync mechanism (own design, 130 params):** independent phase θ∈R⁴ persisting across steps; per step `obs=tanh(P_obs h)`, `θ←θ+dt(ω+κ⊙sin(obs−θ))`, `h←h+gate·(α⊙cosθ)P_injᵀ`. Controls: aux MLP exactly130 params; phase-broken observation via fixed coordinate permutation; cut detached zero injection. Modes always / when-needed (Phase2+eval) / train-only.

## Results (medians over3 seeds)

| Arm | A pass | B pass | A test mean | B test mean | Combined test mean | Overlap | top4 Jaccard | Eff paths A/B | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| BASELINE | 0/0 | 3/3 | 2.46844 | 0.00133239 | 1.23528 | 0.6183 | 0.600 | 2.00/3.66 | 57.14 |
| SYNC_ALWAYS | 0/0 | 3/3 | 3.41249 | 0.00128043 | 1.70716 | 0.6762 | 0.600 | 2.66/4.16 | 89.63 |
| SYNC_WHEN_NEEDED | 0/0 | 3/3 | **2.25076** | 0.00124317 | **1.12600** | 0.7065 | 0.600 | 1.56/3.74 | 70.88 |
| SYNC_TRAIN_ONLY | 0/0 | **0/0** | 3.04574 | **2.35139** | 2.16143 | 0.2779 | 0.143 | 1.12/1.00 | 87.70 |
| AUX_SAME_CAPACITY | 0/0 | **1/1** | 2.32725 | 0.00666600 | 1.16718 | 0.7299 | 0.600 | 3.17/3.90 | 71.20 |
| SYNC_PHASE_BROKEN | 0/0 | 3/3 | 3.33116 | 0.00112525 | 1.66602 | 0.6652 | 0.333 | 2.70/4.09 | 91.34 |
| SYNC_CUT | 0/0 | 3/3 | 2.46844 | 0.00133239 | 1.23528 | 0.6183 | 0.600 | 2.00/3.66 | 64.42 |

- **Frozen criteria vs BASELINE** (retention: A median< AND A pass≥; acquisition: B median≤ AND B pass≥; composite: both-pass≥ AND combined<; all required): SYNC_ALWAYS retention false/acq true/composite false → NOT_SUPPORTED; SYNC_WHEN_NEEDED all true → **SUPPORTED**; SYNC_TRAIN_ONLY all false; AUX retention true/acq false/composite true → NOT_SUPPORTED; PHASE_BROKEN retention false/acq true/composite false → NOT_SUPPORTED; SYNC_CUT exactly equals BASELINE (zero injection, no sync gradient) → NOT_SUPPORTED.
- **Sync-specific** requires SYNC_ALWAYS supported AND all controls not → NOT_SUPPORTED; overall `H16_SYNC_COUPLING_V1_NOT_SUPPORTED`. Mode combined medians: WHEN_NEEDED1.1260 < BASELINE1.2353 < ALWAYS1.7072 < TRAIN_ONLY2.1614.
- **Critical caveat:** TaskA never passed gate in any arm (0/3; best median ~2.25 vs .01) - "retention improved" is only relative NMSE. AUX improved A similarly (2.327 vs 2.251), so capacity may explain part of the WHEN_NEEDED A effect; WHEN_NEEDED uniquely kept TaskB pass3/3. Always-on sync (also coherent coupling) worsened A, so benefit is not monotone in synchronization. Train-only sync collapses TaskB at inference. Phase-broken and cut show no A gain.
- **Theory check:** predictions were (i) coherent phase locking helps only if gains exceed capacity/controls - not confirmed for always-on; (ii) auxiliary capacity alone matches gains - partially supported for A (aux improved A) but aux lost B; (iii) broken phase/cut lose gains - supported for A. The locked-phase benefit appears mode-dependent (only-when-needed), not a general always-on coupling effect. Toy proxy only; broad H16/R18 NOT_VERIFIED.
- **Next hypotheses (to preregister separately):** record phase trajectories and phase-locking order to test actual locking; add a phase-locking loss; test sync re-engaged only when probe loss rises (event-triggered), and a slow/fast two-timescale oscillator bank; measure injection magnitude per phase; test a wider phase bank (k8/16) and per-step dt; compare replay-with-sync-during-eval vs snapshot-then-replay; run on a third task to test cumulative retention.

## Verification and artifacts

- Independent verifier `src/h16sc_verify_v2.py`: **PASS 6/6** (`experiments/h16_sync_coupled_v1/verification.json`):9 pre-run text hashes + dataset SHA256 `56fb7882abfc6e67cc656855061ee79495d3e2237e317911a95f82f8e006118a`; archive43 files/454,920 bytes full hashes;21-run grid all ok; full two-phase training replay all21 runs matches state dicts/metrics/diagnostics max diff0; params, summary, criteria, verdicts, mode medians, ledger(21 new,prior2462,cumulative2483) recomputed.
- **Preserved failure:** v1 verifier `h16sc_verify.py` failed only `archive_manifest_full_hash` because its minimum-file threshold46 was wrong for the complete43-file archive (all hashes matched); `attempt1_verify_error.txt` documents this; frozen v1 unchanged, v2 fixed only the threshold.
- Code: `src/h16_sync_model.py`, `src/h16sc_freeze.py`, `src/h16sc_runner.py`, `src/h16sc_archive_manifest.py`, `src/h16sc_verify.py`, `src/h16sc_verify_v2.py`, reused frozen `src/h10_arc_jepa_v2_model.py` (phi import); config `configs/h16_sync_coupled_v1.json`; prereg `preregistration/H16_SYNC_COUPLED_V1.md`; experiment `experiments/h16_sync_coupled_v1/`; external archive `~/ARC_Library/ARC_AOS_h16_sync_coupled_v1`.
- Limits: synthetic shared-basis two-task quadratic proxy, torch core width14/horizon6, one4-phase130-param oscillator, one130-param aux MLP, 7 arms×3 seeds, 5,000 sequential updates, 6 parallel CPU workers; single-neuron ablation and boundary knockout proxies only; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
