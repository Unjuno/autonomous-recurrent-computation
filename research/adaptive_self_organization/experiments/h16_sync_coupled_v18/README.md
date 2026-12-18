# H16/R18 synchronization mechanism v18: capacity-matched injection-shape controls

Status: **COMPLETE — overall `H16_INJECTION_SHAPE_V1_NOT_SUPPORTED` and `H16_INJECTION_ANY_RANK4_NOT_SUPPORTED`. No module arm improved on BASELINE: TaskA median 3.1216–3.1621 vs 3.0189 (0/3 pass all), TaskB slightly better (.00167–.00174 vs .00192, all 3/3), combined worse (1.5612–1.5814 vs 1.5099). Critically, the oscillator (130 active params), the frozen-phase oscillator (61 active), the fixed-random phase (61 active) and the phase-broken control are nearly indistinguishable from each other (combined 1.5769/1.5624/1.5612/1.5814; order .912/.917/.914/.890), so the small effect is generic to the rank-4 injection path and not to learned oscillatory phase dynamics or phase coherence. Independent verifier v2 PASS 6/6 full training replay max diff 0.** New learning attempts **15** (5 arms ×3 fresh seeds); cumulative ledger **2,780** under user-authorized no-fixed-cap phase.

Fresh data seed `2026131200`, model seeds `2026131201–1203`. Two tasks (order_easy A, static B), modules active Phase2+eval only, torch core width14/horizon6. `FROZEN_PHASE_OSC` freezes omega/kappa/theta0/dt/P_obs; `RANDOM_PHASE` uses a fixed uniform[-π,π] phase sequence (seed+500000) with only alpha/gate/P_inj learnable. Both controls have 61 active learnable sync parameters and identical injection form. Config asserts at construction (`ARM_MODULE` mapping, active-param count 61). 15 runs all `ok`.

## Results (medians over 3 seeds)

| Arm (active sync params) | A pass | B pass | A mean | B mean | Combined | Order | Target err | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BASELINE (0) | 0/3 | 3/3 | **3.0189** | 0.0019239 | **1.5099** | — | — | 53.3 |
| OSCILLATOR (130) | 0/3 | 3/3 | 3.1530 | 0.0017005 | 1.5769 | 0.9122 | 0.6247 | 70.0 |
| FROZEN_PHASE_OSC (61) | 0/3 | 3/3 | 3.1239 | 0.0017356 | 1.5624 | 0.9170 | 0.6493 | 62.2 |
| RANDOM_PHASE (61) | 0/3 | 3/3 | 3.1216 | 0.0016720 | 1.5612 | 0.9139 | 0.6422 | 56.9 |
| PHASE_BROKEN (130) | 0/3 | 3/3 | 3.1621 | 0.0017153 | 1.5814 | 0.8898 | 0.5394 | 59.9 |

- **Frozen criteria vs BASELINE** (retention A median< and pass≥; acquisition B median≤ and pass≥; composite both-pass≥ and combined<): retention false for every module arm, acquisition true, composite false → all `H16V18_*_NOT_SUPPORTED`.
- **Oscillator-specific** (OSCILLATOR supported and both shape controls not) fails because the oscillator itself is not supported → `H16_INJECTION_SHAPE_V1_NOT_SUPPORTED`. **Any rank-4 injection** fails because neither shape control is supported → `H16_INJECTION_ANY_RANK4_NOT_SUPPORTED`.
- **Interpretation:** with active capacity matched between the frozen-phase and random-phase controls (61 each) and identical injection shape, all four module variants land in the same small band (slightly worse A/combined, slightly better B than baseline), including the phase-broken control. This is consistent with the earlier conclusion that the injection is a generic perturbation/extra path, not a synchronizing clock; no variant, learned or not, yields a supported gain. Toy proxy only; broad H16/R18/final targets NOT_VERIFIED.
- **Preserved failures:** `attempt1_runner_error.txt` (first v18 runner was effectively the v10 runner due to a missed replacement; it overwrote v10 archive files with byte-identical deterministic content and crashed; frozen v1 restored to its manifested hash and the correct runner rebuilt), `attempt2_runner_error.txt` (the span replacement deleted `phase_flags`; runner_v3/verifier_v2 restored it verbatim).
- **Next hypotheses:** injection rank sweep {1,2,4,8}; injection into readout vs state; learned per-step schedule without phase; phase-locking as a predictor in a task where phases carry information.

## Verification and limits

Independent verifier `h16v18_verify_v2.py`: **PASS 6/6**. Pre-run manifest10 text hashes+dataset SHA256 `4972e9f1b05113be1615c34eb85f343e9c24a28b88e5ca1adb1307a3a11f4561`; archive31 files / 418,778 bytes full hashes (data1, records15, checkpoints15); 15-run grid all `ok`; verifier replays both phases for all15 runs with the same module wiring and construction asserts, matches active-param counts, final state dicts, metrics and diagnostics max diff0; summary, criteria, verdicts and ledger(15 new, prior2765, cumulative2780) recomputed. Limits: synthetic shared-basis order_easy/static two-task proxy, torch core width14 horizon6, oscillator variants with 130 or 61 active sync parameters, 5 arms×3 fresh seeds, 5,000 sequential updates, 6 parallel CPU workers; single-neuron ablation/boundary and phase proxies only; verifier replays full training trajectories and asserts module wiring; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
