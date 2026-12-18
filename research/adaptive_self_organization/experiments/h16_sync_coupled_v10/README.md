# H16/R18 synchronization mechanism v10: identical-shape linear-relaxation coupling control (P3 test)

Status: **COMPLETE — overall `H16_SYNC_COUPLING_V10_NOT_SUPPORTED` and `H16_P3_PREDICTION_NOT_SUPPORTED`. No module arm improved retention over BASELINE (TaskA median 3.2013–3.668 vs 3.1583; all 0/3 pass), so P3's premise (an oscillator gain to be explained by capacity) was not met. The shape-controlled comparison is still informative: OSCILLATOR and PHASE_BROKEN behaved almost identically (combined 1.8303 vs 1.8349; B .0017979 vs .0018109), CUT was bit-identical to BASELINE (combined 1.5804, zero injection), and LINEAR_COUPLING (same 130 parameters, same rank-4 injection shape, but linear phase relaxation and θ-based injection) was closest to baseline (combined 1.6020). This indicates the injection path perturbs the shared circuit regardless of phase coherence, and the oscillatory (sin/cos) form is not what produces any effect. Independent verifier PASS 6/6 full training replay max diff 0.** New learning attempts **15** (5 arms ×3 fresh seeds); cumulative ledger **2,711** under user-authorized no-fixed-cap phase.

Fresh data seed `2026130600`, model seeds `2026130601–0603`. Two tasks (order_easy A, static mixer B), Phase1 A 2,500 + Phase2 B 2,500, module arms active Phase2+eval only, plain ARC-style torch core width14/horizon6, 130-param sync or shape-matched linear coupling, batch32 lr0.001 clip1, gate .01, CPU single thread/run6 workers. 15 runs all `ok`.

## Results (medians over 3 seeds)

| Arm (params) | A pass | B pass | A mean | B mean | Combined | Order | Target err | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BASELINE (196) | 0/3 | 3/3 | **3.1583** | 0.0030461 | **1.5804** | — | — | 52.3 |
| OSCILLATOR (326) | 0/3 | 3/3 | 3.6587 | 0.0017979 | 1.8303 | 0.8911 | 0.5669 | 68.7 |
| LINEAR_COUPLING (326) | 0/3 | 3/3 | 3.2013 | 0.0025755 | 1.6020 | 0.8615 | 0.5992 | 67.0 |
| PHASE_BROKEN (326) | 0/3 | 3/3 | 3.6680 | 0.0018109 | 1.8349 | 0.8852 | 0.5693 | 70.8 |
| CUT (326) | 0/3 | 3/3 | 3.1583 | 0.0030461 | 1.5804 | 0.9152 | 0.6476 | 52.4 |

- **Frozen criteria vs BASELINE** (retention A median< AND pass≥; acquisition B median≤ AND pass≥; composite both-pass≥ AND combined<): retention false for every module arm; acquisition true; composite false → all `H16V10_*_NOT_SUPPORTED`.
- **P3 specificity:** `H16_P3_PREDICTION_SUPPORTED` requires a gain (OSCILLATOR or LINEAR_COUPLING supported), LINEAR_COUPLING supported, and both controls unsupported, with LINEAR combined ≤ OSCILLATOR. The first condition fails (no gain), so **`H16_P3_PREDICTION_NOT_SUPPORTED`**; overall `H16_SYNC_COUPLING_V10_NOT_SUPPORTED`.
- **Shape-controlled evidence:** OSCILLATOR ≈ PHASE_BROKEN (phase coherence irrelevant), CUT = BASELINE exactly (the effect requires injection), LINEAR_COUPLING least harmful. Any injection slightly hurts old-task retention while improving new-task median; this is consistent with a generic perturbation/capacity path, not with a synchronizing clock.
- **Provenance note:** the frozen manifest lists `src/h16_sync_model_v5.py` (the base class dependency) but not the thin `src/h16_sync_model_v10.py` subclass; the subclass is committed and fully determined by the listed base plus the preregistered linear-control definition.
- Toy proxy only; broad H16/R18/final targets NOT_VERIFIED.

## Verification and limits

Independent verifier `h16v10_verify.py`: **PASS 6/6**. Pre-run manifest10 text hashes+dataset SHA256 `eb328a4340735e9c4e069a928980df1584586ecb3eb54e717626c6d00c64231c`; archive31 files / 416,461 bytes full hashes (data1, records15, checkpoints15); 15-run grid all `ok`; verifier replays both phases for all15 runs, matches eval flags, final state dicts, task metrics and diagnostics max diff0; params (196/326), summary, criteria, verdicts and ledger(15 new, prior2696, cumulative2711) recomputed. Limits: synthetic shared-basis order-easy/static two-task proxy, torch core width14 horizon6, one 4-phase 130-param oscillator or identical-shape linear-relaxation control, 5 arms×3 fresh seeds, 5,000 sequential updates, 6 parallel CPU workers; module arms active Phase2+eval only; single-neuron ablation/boundary/phase proxies only; verifier replays full training trajectories; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
