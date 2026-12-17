# H16/R18 independent synchronization mechanism coupled to ARC recurrent computation v1

Status: **COMPLETE — overall `H16_SYNC_COUPLING_V1_NOT_SUPPORTED` and `H16_SYNC_SPECIFIC_EFFECT_NOT_SUPPORTED`. `SYNC_WHEN_NEEDED` (sync only from Phase2 onward) was the only arm meeting all frozen criteria vs BASELINE (TaskA median 2.2508<2.4684, TaskB preserved 3/3, combined 1.1260<1.2353) → `H16_SYNC_WHEN_NEEDED_SUPPORTED`, but always-on sync worsened retention (A 3.4125, combined 1.7072), train-only sync collapsed TaskB at inference (2.3514, 0/3), and all controls (aux same capacity, phase-broken, cut) were NOT supported. Importantly TaskA never passed the NMSE gate in ANY arm (best median ~2.25 vs .01): "retention improved" is relative NMSE only, not actual retention. Independent verifier v2 PASS 6/6 full training replay max diff 0.** New learning attempts **21** (7 arms ×3 fresh seeds); cumulative ledger **2,483** under user-authorized no-fixed-cap phase.

Fresh data seed `2026129200`, model seeds `2026129201–9203`. Raw uniform[-1,1]^2 split train2048/probe512/validation512/test2048. Shared basis `b=[.5u²,.5v²,.5uv]`; fresh mixers TaskA/TaskB as frozen; targets at readout steps2/4/6 of an ARC-style torch core width14, horizon6, fixed readout `(h[12]-h[13])/√2`, task-channel input. Sequential protocol Phase1 TaskA 2,500 updates then Phase2 TaskB 2,500 updates (5,000 total), Adam lr0.001 jointly over core + sync/aux parameters, batch32, clip1, CPU single thread per run (6 parallel workers).

**Sync mechanism (own design, independent state/parameters, 130 params):** phase θ∈R⁴ persisting across the six recurrence steps; per step `obs=tanh(P_obs h)`, `θ←θ+dt(ω+κ⊙sin(obs−θ))`, `h←h+gate·(α⊙cosθ)P_injᵀ`. Controls: `AUX_SAME_CAPACITY` non-synchronous MLP with exactly130 params; `SYNC_PHASE_BROKEN` observation from a fixed coordinate permutation; `SYNC_CUT` detached zero injection. Modes: always-on, when-needed (Phase2+eval), train-only.

## Results (medians over 3 seeds)

| Arm | A val/test pass | B val/test pass | A test mean | B test mean | Combined test mean | Overlap A-B | top4 Jaccard | Eff neurons A/B | Eff temporal paths A/B | Params | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|
| BASELINE | 0/0 | 3/3 | 2.46844 | 0.00133239 | 1.23528 | 0.6183 | 0.600 | 6.63/9.10 | 2.00/3.66 | 196 | 57.14 |
| SYNC_ALWAYS | 0/0 | 3/3 | 3.41249 | 0.00128043 | 1.70716 | 0.6762 | 0.600 | 5.97/10.05 | 2.66/4.16 | 326 | 89.63 |
| SYNC_WHEN_NEEDED | 0/0 | 3/3 | **2.25076** | 0.00124317 | **1.12600** | 0.7065 | 0.600 | 6.46/9.11 | 1.56/3.74 | 326 | 70.88 |
| SYNC_TRAIN_ONLY | 0/0 | **0/0** | 3.04574 | **2.35139** | 2.16143 | 0.2779 | 0.143 | 7.32/5.30 | 1.12/1.00 | 326 | 87.70 |
| AUX_SAME_CAPACITY | 0/0 | **1/1** | 2.32725 | 0.00666600 | 1.16718 | 0.7299 | 0.600 | 8.29/9.36 | 3.17/3.90 | 326 | 71.20 |
| SYNC_PHASE_BROKEN | 0/0 | 3/3 | 3.33116 | 0.00112525 | 1.66602 | 0.6652 | 0.333 | 6.77/9.78 | 2.70/4.09 | 326 | 91.34 |
| SYNC_CUT | 0/0 | 3/3 | 2.46844 | 0.00133239 | 1.23528 | 0.6183 | 0.600 | 6.63/9.10 | 2.00/3.66 | 326 | 64.42 |

- **Frozen criteria vs BASELINE** (retention: A median< AND A pass≥; acquisition: B median≤ AND B pass≥; composite: both-pass≥ AND combined<; all required):
  - SYNC_ALWAYS: retention false (3.4125>2.4684), acquisition true, composite false → `H16_SYNC_ALWAYS_NOT_SUPPORTED`.
  - SYNC_WHEN_NEEDED: retention true, acquisition true, composite true → **`H16_SYNC_WHEN_NEEDED_SUPPORTED`**.
  - SYNC_TRAIN_ONLY: all false (TaskB collapses without sync at inference) → NOT_SUPPORTED.
  - AUX_SAME_CAPACITY: retention true (2.32725<2.4684), acquisition false (B 1/3, median .006666), composite true → NOT_SUPPORTED.
  - SYNC_PHASE_BROKEN: retention false, acquisition true, composite false → NOT_SUPPORTED.
  - SYNC_CUT: exactly equals BASELINE metrics (zero injection, no gradient to sync) → retention/composite false (not strict <) → NOT_SUPPORTED.
- **Sync-specific effect** (requires SYNC_ALWAYS supported AND all controls not): `H16_SYNC_SPECIFIC_EFFECT_NOT_SUPPORTED`; overall `H16_SYNC_COUPLING_V1_NOT_SUPPORTED`. Mode combined medians: WHEN_NEEDED 1.1260 < BASELINE 1.2353 < ALWAYS 1.7072 < TRAIN_ONLY 2.1614.
- **TaskA was never actually retained** in any arm (0/3 pass, best median NMSE ~2.25 vs gate .01): relative NMSE improvement in WHEN_NEEDED only. AUX also improved A similarly (2.327 vs 2.251), so capacity may explain part of the A effect; WHEN_NEEDED's distinguishing property is preserved TaskB pass (aux lost it). PHASE_BROKEN/CUT showed no A gain, consistent with needing coherent coupling to ARC for the A effect, but ALWAYS (also coherent) was worse → mode-dependent, not monotone in synchronization.
- **Interpretation:** in this proxy, "synchronize only when a new task arrives" is the only supported mode, and the pre-registered primary always-on sync plus specificity criterion failed. Task-level retention remains catastrophic in absolute terms; no claim of solved retention. Effective temporal paths for TaskB rise under ALWAYS and PHASE_BROKEN but fall for WHEN_NEEDED and TRAIN_ONLY with mostly reversed ordering; ablation-overlap differences are small and not decisive. Toy proxy only; broad H16/R18 NOT_VERIFIED.

## Verification and limits

Independent verifier `h16sc_verify_v2.py`: **PASS 6/6**. Pre-run manifest9 text hashes + dataset SHA256 `56fb7882abfc6e67cc656855061ee79495d3e2237e317911a95f82f8e006118a`; archive43 files / 454,920 bytes full hashes (data1, records21, checkpoints21); 21-run grid all `ok`; verifier independently replays both training phases (5,000 updates) for all21 runs in parallel workers from seeds/minibatch RNG, matches final state dicts max diff0, val/test NMSE/pass/means max diff0, neuron-ablation and temporal-boundary diagnostics max diff0, params (196/326; sync130, aux130), summary, criteria, verdicts, mode medians and ledger(21 new, prior2462, cumulative2483) recomputed. Preserved failure: v1 verifier's archive minimum-file threshold 46 was wrong for this study's complete 43-file archive (all hashes matched); `attempt1_verify_error.txt` documents it, frozen v1 unchanged, v2 fixed only that threshold. Limits: synthetic shared-basis two-task quadratic proxy, ARC-style torch core width14 horizon6, one 4-phase 130-param sync oscillator, one 130-param aux MLP, fixed-permutation phase-broken and detached-zero cut controls, 7 arms×3 fresh seeds, Phase1 2,500+Phase2 2,500 updates, 6 parallel CPU workers; single-neuron ablation and boundary-knockout proxies only; no spectral decomposition proof, full circuit equivalence, biological validation, build/transport/contention economics or broad H16/R18/final-target claim.
