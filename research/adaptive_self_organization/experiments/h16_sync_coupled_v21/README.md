# H16/R18 synchronization mechanism v21: readout-vs-state injection location at exactly matched capacity

Status: **COMPLETE — overall `H16_INJECTION_LOCATION_V1_SUPPORTED` with `H16_INJECTION_LOCATION_SPECIFIC`. `READOUT_INJ_R4` (injection only into readout pair h[12],h[13]) was the only module arm meeting all frozen criteria vs BASELINE (A 1.2838, B 0.00069269, combined .64226 vs baseline 1.4138/0.0016411/.70727), while the exactly-capacity-matched `STATE_INJ_R4` (same 130 active sync parameters, full-state injection) was NOT supported (A 1.7615, combined .88098), as were `PHASE_BROKEN_R4` (.87835) and `FIXED_INJ_R4` (.83966). This is the first arm in the sync series to beat the baseline on the frozen criteria, and the location comparison is exactly capacity-matched (130 vs 130 active parameters, both rank-4 oscillators). Caveat: the phase-broken and fixed-projection controls are state-injection arms, so there is no readout-side control; TaskA still never passed (0/3 all arms) and the effect rests on medians with equal pass counts. Independent verifier PASS 6/6 full training replay max diff 0.** New learning attempts **15** (5 arms ×3 fresh seeds); cumulative ledger **2,854** under user-authorized no-fixed-cap phase.

Fresh data seed `2026131600`, model seeds `2026131601–1603`. Two tasks (order_easy A, static B), modules active Phase2+eval only, torch core width14/horizon6; `READOUT_INJ_R4` adds the injected vector only at indices12,13 via a mask; `STATE_INJ_R4` adds it to the full state; `FIXED_INJ_R4` freezes `P_inj`; `PHASE_BROKEN_R4` permutes the observation. Construction asserts on n_phase, phase mode, injection location and `P_inj.requires_grad`. 15 runs all `ok`.

## Results (medians over 3 seeds)

| Arm (sync params) | A pass | B pass | A mean | B mean | Combined | CPU s |
|---|---:|---:|---:|---:|---:|---:|
| BASELINE (0) | 0/3 | 3/3 | 1.4138 | 0.0016411 | 0.70727 | 54.6 |
| STATE_INJ_R4 (130) | 0/3 | 3/3 | 1.7615 | 0.00065586 | 0.88098 | 71.2 |
| READOUT_INJ_R4 (130) | 0/3 | 3/3 | **1.2838** | 0.00069269 | **0.64226** | 70.0 |
| PHASE_BROKEN_R4 (130) | 0/3 | 3/3 | 1.7562 | 0.00064292 | 0.87835 | 71.2 |
| FIXED_INJ_R4 (130) | 0/3 | 3/3 | 1.6786 | 0.00094953 | 0.83966 | 64.5 |

- **Frozen criteria vs BASELINE** (retention A median< and pass≥; acquisition B median≤ and pass≥; composite both-pass≥ and combined<): only `READOUT_INJ_R4` meets all three → `H16V21_READOUT_INJ_R4_SUPPORTED`; the others `NOT_SUPPORTED`.
- **Location specificity:** exactly one of state/readout supported and its combined strictly lower → `H16_INJECTION_LOCATION_SPECIFIC`; overall `H16_INJECTION_LOCATION_V1_SUPPORTED`.
- **Interpretation:** at exactly matched active capacity, injecting into the readout pair helps while full-state injection hurts relative to baseline - a location effect, not a capacity effect. This is the first supported module in the series but it is a single 3-seed median result with no readout-side phase-broken or fixed-projection control, and TaskA is never retained; treat as a hypothesis-generating narrow positive. Toy proxy only; broad H16/R18/final targets NOT_VERIFIED.
- **Next hypotheses:** readout-side phase-broken and fixed-projection controls; readout injection with larger ranks; readout injection on the three-task retention protocol; combine readout injection with replay.

## Verification and limits

Independent verifier `h16v21_verify.py`: **PASS 6/6**. Pre-run manifest11 text hashes+dataset SHA256 `17ed235c0e817a36342d4f7b2b5a94a1fb0a4d197e33c2dc63760150b18d4dc4`; archive31 files / 417,766 bytes full hashes (data1, records15, checkpoints15); 15-run grid all `ok`; full replay all15 with the same wiring matches state dicts, metrics and diagnostics max diff0; params (196/326), n_phase/injection-location/P_inj asserts, summary, criteria, verdicts and ledger(15 new, prior2839, cumulative2854) recomputed. Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, torch core width14 horizon6, rank-4 oscillators at exactly equal active capacity (130) between the two locations, fixed-injection and phase-broken controls (state side only), 5 arms×3 fresh seeds, 5,000 sequential updates, 6 parallel CPU workers; single-neuron ablation/boundary and phase proxies only; verifier replays full training trajectories and asserts wiring; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
