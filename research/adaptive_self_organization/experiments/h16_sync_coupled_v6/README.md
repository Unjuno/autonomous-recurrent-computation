# H16/R18 synchronization mechanism v6: learnable order-easy time-dependent task with target-phase locking

Status: **COMPLETE — overall NOT_SUPPORTED (`H16_SYNC_COUPLING_V5_NOT_SUPPORTED` label; see erratum) and sync-specific NOT_SUPPORTED; all four non-baseline arms NOT_SUPPORTED. Even the order-easy task (0.5u at step2, 0.5v at step4, 0.25(u+v) at step6) was NOT learned by any arm (A test pass 0/3 everywhere; A medians 1.03–7.46 normalized, worse than zero prediction), repeating v4/v5: this width14/horizon6/fixed-readout core does not learn multi-step time-dependent targets in 5,000 updates. Target-phase locking again lowered the ideal-clock phase error (.2861 vs .5363/.5447) but also lowered the order parameter (.3244 vs .80/.81) and did not improve TaskB median vs baseline (.00443 vs .00183, all 3 seeds pass). Independent verifier v2 PASS 6/6 full training replay max diff 0.** New learning attempts **15** (5 arms ×3 fresh seeds); cumulative ledger **2,582** under user-authorized no-fixed-cap phase.

Fresh data seed `2026129800`, model seeds `2026129801–9803`. Raw uniform[-1,1]^2 split train2048/probe512/validation512/test2048. TaskA `order_easy`: target columns at read steps2/4/6 are `[0.5u, 0.5v, 0.25(u+v)]` (different function per time step). TaskB `static`: quadratic basis mixer. A→B sequential Phase1 2,500 + Phase2 2,500 updates, ARC-style torch core width14/horizon6/fixed readout, sync oscillator θ∈R⁴ 130 params, arms BASELINE/SYNC_ALWAYS/SYNC_TARGET_LOCK/AUX_SAME_CAPACITY/SYNC_PHASE_BROKEN, batch32 lr.001 clip1 CPU single thread/run6 workers. 15 runs all `ok`, no failures.

## Results (medians over 3 seeds)

| Arm (params) | A pass | B pass | A test mean | B test mean | Combined | Overlap | Jaccard | Phase order | Target phase error | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BASELINE (196) | 0/3 | 3/3 | **1.33375** | **0.00182531** | **0.66779** | 0.6003 | 0.333 | — | — | 56.70 |
| SYNC_ALWAYS (326) | 0/3 | 3/3 | 2.70512 | 0.00252155 | 1.35382 | 0.4621 | 0.333 | 0.7972 | 0.5363 | 90.64 |
| SYNC_TARGET_LOCK (326) | 0/3 | 3/3 | 4.25322 | 0.00443031 | 2.12858 | 0.5378 | 0.333 | 0.3244 | **0.2861** | 96.47 |
| AUX_SAME_CAPACITY (326) | 0/3 | 2/3 | 5.35769 | 0.00405922 | 2.68088 | 0.5409 | 0.333 | — | — | 70.13 |
| SYNC_PHASE_BROKEN (326) | 0/3 | 3/3 | 2.72062 | 0.00137096 | 1.36137 | 0.4849 | 0.333 | 0.8118 | 0.5447 | 87.30 |

- **Frozen criteria vs BASELINE** (retention A median< AND pass≥; acquisition B median≤ AND pass≥; composite both-pass≥ AND combined<): retention false for all (A worse; A pass equal 0); acquisition false for all except PHASE_BROKEN (B medians above baseline for sync/aux); composite false for all. All `H16V6_*_NOT_SUPPORTED`.
- **Target-phase locking:** target error .2861 vs .5363/.5447 shows the clock penalty acts on θ, but order falls to .3244 and no task metric improves; same pattern as v5 on a different (easier) task.
- **Order-easy task not learned:** baseline A median 1.33375 (normalized NMSE > 1 means worse than predicting zero), so the core cannot fit even simple per-step-varying linear targets within this budget. This limits what any sync study on time-dependent tasks can show at this scale.
- **Naming erratum:** runner_v2 emits sync-specific/overall labels with the V5 suffix (template artifact); per-arm labels are H16V6_. Semantics identical (NOT_SUPPORTED); documented in `verdict_label_erratum.txt`; frozen files unchanged.
- **Preserved failures:** `attempt1_freeze_manifest_error.txt` (manifest written under the v5 filename, renamed unchanged); `attempt2_runner_error.txt` (runner referenced the v5 dataset filename, stopped before any record; runner_v2/verifier_v2 fixed only that filename).
- **Interpretation:** sync and target-clock locking still provide no behavioral benefit on time-dependent tasks, and the time-dependent task family itself remains beyond the bounded core. Toy proxy only; broad H16/R18 NOT_VERIFIED.
- **Next hypotheses:** much longer training or smaller task (single time-varying output), per-step clock features injected as input rather than state, alternating sync/core optimization, and testing sync where the core demonstrably learns a time-dependent function first.

## Verification and limits

Independent verifier `h16v6_verify_v2.py`: **PASS 6/6**. Pre-run manifest (renamed)10 text hashes+dataset SHA256 `fdad25856a80c8a6c6314d1a7984d4d84205f2f3f2b019b019f9d66d92b72ab8`; archive31 files / 413,206 bytes full hashes (data1, records15, checkpoints15); 15-run grid all `ok`; verifier replays both phases for all15 runs, matches eval flags, final state dicts max diff0, all task val/test NMSE/pass/means max diff0, neuron/boundary/phase/target diagnostics max diff0, params (196/326; sync130, aux130), summary, criteria, verdicts and ledger(15 new, prior2552, cumulative2567) recomputed. Limits: synthetic shared-basis order-easy/static two-task proxy, torch core width14 horizon6, one 4-phase 130-param oscillator, one 130-param aux MLP, 5 arms×3 fresh seeds, 5,000 sequential updates, 6 parallel CPU workers; single-neuron ablation, boundary knockout and phase proxies only; verifier replays full training trajectories; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
