# H16/R18 synchronization mechanism v22: readout-side control study

Status: **COMPLETE — overall `H16_READOUT_INJECTION_V1_NOT_SUPPORTED` with `H16_READOUT_NOT_SPECIFIC` and `H16_READOUT_NO_RANK_EFFECT`. The v21 readout-pair positive replicated (`READOUT_R4` A 1.9205/B .0021823/combined .96097 vs BASELINE 2.2767/.002425/1.1393) but was NOT specific: the readout-side phase-broken control (A 1.9221/B .0022788/combined .96178) and fixed-projection control (A 2.088/B .0018262/combined 1.0449) also met all frozen criteria. Rank8 did not help (A 2.4362, combined 1.2191; broken R8 1.2414). So readout injection acts like a generic rank-4 path, not a synchronizing or learned-projection mechanism; the v21 hypothesis-generating positive is not confirmed as sync-specific. TaskA still never passed (0/3 all arms). Independent verifier v2 PASS 6/6 full training replay max diff 0.** New learning attempts **18** (6 arms ×3 fresh seeds); cumulative ledger **2,872** under user-authorized no-fixed-cap phase.

Fresh data seed `2026131700`, model seeds `2026131701–1703`. Readout-pair injection (mask to h[12],h[13]) at rank4 or rank8; phase-broken via permuted observation; fixed via `P_inj` freeze; construction asserts on rank, phase mode, injection location and `P_inj.requires_grad`. 18 runs all `ok`.

## Results (medians over 3 seeds)

| Arm (sync params) | A pass | B pass | A mean | B mean | Combined | CPU s |
|---|---:|---:|---:|---:|---:|---:|
| BASELINE (0) | 0/3 | 3/3 | 2.2767 | 0.002425 | 1.1393 | 56.5 |
| READOUT_R4 (130) | 0/3 | 3/3 | 1.9205 | 0.0021823 | 0.96097 | 75.0 |
| READOUT_R4_BROKEN (130) | 0/3 | 3/3 | 1.9221 | 0.0022788 | 0.96178 | 73.4 |
| READOUT_R4_FIXED (130) | 0/3 | 3/3 | 2.0880 | 0.0018262 | 1.0449 | 69.2 |
| READOUT_R8 (258) | 0/3 | 3/3 | 2.4362 | 0.0012128 | 1.2191 | 69.9 |
| READOUT_R8_BROKEN (258) | 0/3 | 3/3 | 2.4808 | 0.0011977 | 1.2414 | 70.9 |

- **Frozen criteria vs BASELINE** (retention A median< and pass≥; acquisition B median≤ and pass≥; composite both-pass≥ and combined<): READOUT_R4, READOUT_R4_BROKEN and READOUT_R4_FIXED each meet all three → SUPPORTED; READOUT_R8 and READOUT_R8_BROKEN fail retention (A worse) → NOT_SUPPORTED.
- **Specificity:** `readout_specific` requires READOUT_R4 supported while both readout-side controls are not; both controls are supported → `H16_READOUT_NOT_SPECIFIC`. `readout_rank_effect` requires R8 supported and lower combined than R4; false → `H16_READOUT_NO_RANK_EFFECT`. Overall `H16_READOUT_INJECTION_V1_NOT_SUPPORTED`.
- **Interpretation:** the readout-side benefit is a generic effect of the extra rank-4 injected path (present with scrambled phase and with a frozen random projection), not phase coherence or learned projection content; rank8 is worse. This closes the v21 caveat negatively and is consistent with the capacity/generic-perturbation picture from v10/v18/v20. Toy proxy only; broad H16/R18/final targets NOT_VERIFIED.
- **Next hypotheses:** readout injection on the three-task retention protocol; injection directly into the readout scalar (add a learned scalar to the output) vs the two hidden dims; rank sweep with exact active-capacity match on the readout side; combine with replay.

## Verification and limits

Independent verifier `h16v22_verify_v2.py`: **PASS 6/6**. Pre-run manifest11 text hashes+dataset SHA256 `02b969741517d742d07cc730fa2509f69ddbdd7eaec20252a93c05c163b0aca8`; archive37 files / 443,029 bytes full hashes (data1, records18, checkpoints18); 18-run grid all `ok`; full replay all18 with the same readout/rank/phase/freeze wiring matches state dicts, metrics and diagnostics max diff0; params (196/326/454), asserts, summary, criteria, verdicts and ledger(18 new, prior2854, cumulative2872) recomputed. Preserved failure: `attempt1_verify_error.txt` (`len(runs)==15` literal; v2 fixed only that). Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, torch core width14 horizon6, readout-pair injection at rank4/8 with phase-broken and fixed-projection controls, 6 arms×3 fresh seeds, 5,000 sequential updates, 6 parallel CPU workers; single-neuron ablation/boundary and phase proxies only; verifier replays full training trajectories and asserts wiring; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
