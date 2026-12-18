# H16/R18 synchronization mechanism v20: fixed random injection projection per rank

Status: **COMPLETE — overall `H16_FIXED_PROJECTION_V1_SUPPORTED` under the frozen rule, with `H16_FIXED_INJ_LEARNED_PROJECTION_IRRELEVANT` and `H16_FIXED_INJ_RANK_MONOTONE`. `FIXED_INJ_R8` was the only module arm meeting all criteria vs BASELINE (A 1.4203, B .0016009, combined .71178 vs baseline .95014); FIXED_INJ_R1/R2/R4 and OSCILLATOR_R4/PHASE_BROKEN_R4 did not. Freezing `P_inj` at rank 4 did not hurt relative to the full oscillator (combined 1.0156 vs 1.3661; both NOT supported), so the learned injection projection is not what drives outcomes. As before, no arm passed TaskA (0/3 all arms) and the phase-broken rank-4 control behaved like the oscillator (1.354 vs 1.3661). Capacity disclosure: fixed-injection arms have 18k+2 active sync parameters vs the oscillator's 32k+2. Independent verifier v2 PASS 6/6 full training replay max diff 0.** New learning attempts **21** (7 arms ×3 fresh seeds); cumulative ledger **2,839** under user-authorized no-fixed-cap phase.

Fresh data seed `2026131500`, model seeds `2026131501–1503`. Two tasks (order_easy A, static B), modules active Phase2+eval only, torch core width14/horizon6; `n_phase` per arm; `FIXED_INJ_*` freeze `P_inj` via `CoupledSyncARCV20.freeze_p_inj()` with construction asserts. 21 runs all `ok`.

## Results (medians over 3 seeds)

| Arm (sync params) | A pass | B pass | A mean | B mean | Combined | CPU s |
|---|---:|---:|---:|---:|---:|---:|
| BASELINE (0) | 0/3 | 3/3 | **1.8980** | 0.0027781 | 0.95014 | 53.7 |
| OSCILLATOR_R4 (130) | 0/3 | 3/3 | 2.7307 | 0.0014170 | 1.3661 | 70.0 |
| FIXED_INJ_R1 (34) | 0/3 | 3/3 | 2.1356 | 0.0026874 | 1.0690 | 66.9 |
| FIXED_INJ_R2 (66) | 0/3 | 3/3 | 2.1275 | 0.0027140 | 1.0651 | 66.7 |
| FIXED_INJ_R4 (130) | 0/3 | 3/3 | 2.0289 | 0.0023246 | 1.0156 | 67.7 |
| FIXED_INJ_R8 (258) | 0/3 | 3/3 | **1.4203** | **0.0016009** | **0.71178** | 68.9 |
| PHASE_BROKEN_R4 (130) | 0/3 | 3/3 | 2.7070 | 0.0015145 | 1.3540 | 66.5 |

- **Frozen criteria vs BASELINE** (retention A median< and pass≥; acquisition B median≤ and pass≥; composite both-pass≥ and combined<): only `FIXED_INJ_R8` meets all three → SUPPORTED; all others NOT_SUPPORTED.
- **Specificity:** `learned_p_inj_irrelevant` holds because OSCILLATOR_R4 and FIXED_INJ_R4 share the same supported status (both false) and fixed R4 combined (1.0156) ≤ oscillator R4 (1.3661) → `H16_FIXED_INJ_LEARNED_PROJECTION_IRRELEVANT`. `fixed_inj_rank_monotone` holds (combined 1.0690 ≥ 1.0651 ≥ 1.0156 ≥ 0.71178) → `H16_FIXED_INJ_RANK_MONOTONE`. Overall requires any fixed-inj supported AND learned-irrelevant → **`H16_FIXED_PROJECTION_V1_SUPPORTED`**.
- **Interpretation:** the small gains track injection width/capacity, not the learned content of the projection, and not phase coherence (broken R4 ≈ oscillator R4). TaskA is never retained. The supported rank-8 fixed-projection arm is consistent with v19's rank-8 capacity effect. Toy proxy only; broad H16/R18/final targets NOT_VERIFIED.

## Verification and limits

Independent verifier `h16v20_verify_v2.py`: **PASS 6/6**. Pre-run manifest10 text hashes+dataset SHA256 `c855cc8d6507aecb6aa420bca6802660db23747d6b5174f153f38d814b54191c`; archive43 files / 462,070 bytes full hashes (data1, records21, checkpoints21); 21-run grid all `ok`; full replay all21 with the same wiring and `P_inj` freeze asserts matches state dicts, metrics and diagnostics max diff0; params (196/230/262/326/454), n_phase asserts, summary, rank/fixed-projection tests, verdicts and ledger(21 new, prior2818, cumulative2839) recomputed. Preserved failure: `attempt1_verify_error.txt` (`len(runs)==15` literal; v2 fixed only that). Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, torch core width14 horizon6, oscillator ranks 1/2/4/8, fixed-injection controls with 18k+2 active sync parameters vs oscillator 32k+2 (disclosed partial capacity match), phase-broken control at rank4, 7 arms×3 fresh seeds, 5,000 sequential updates, 6 parallel CPU workers; single-neuron ablation/boundary and phase proxies only; verifier replays full training trajectories and asserts wiring; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
