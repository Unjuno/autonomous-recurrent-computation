# H16/R18 synchronization mechanism v19: injection rank sweep {1,2,4,8}

Status: **COMPLETE — overall `H16_RANK_SWEEP_V1_NOT_SUPPORTED`; `H16_RANK_ANY_SUPPORTED` but `H16_RANK_NOT_MONOTONE`. Ranks 4 and 8 met the frozen criteria vs BASELINE (rank4 best combined 1.0493, A 2.0974; rank8 1.4716) while ranks 1–2 did not (1.8026/1.9885 vs baseline 1.7992), and the phase-broken rank-8 control also met criteria (combined 1.4412, even better than the real rank8 1.4716). No arm passed TaskA (all 0/3); TaskB passed 3/3 in every arm. Sync parameter counts were 34/66/130/258 for ranks 1/2/4/8. Independent verifier v2 PASS 6/6 full training replay max diff 0.** New learning attempts **18** (6 arms ×3 fresh seeds); cumulative ledger **2,798** under user-authorized no-fixed-cap phase.

Fresh data seed `2026131300`, model seeds `2026131301–1303`. Two tasks (order_easy A, static B), modules active Phase2+eval only, torch core width14/horizon6; `n_phase` per arm sets injection rank; explicit `ARM_MODULE` mapping plus construction asserts on `n_phase` and phase mode. 18 runs all `ok`.

## Results (medians over 3 seeds)

| Arm (sync params) | A pass | B pass | A mean | B mean | Combined | Order | Target err | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BASELINE (0) | 0/3 | 3/3 | 3.5969 | 0.0016028 | 1.7992 | — | — | 53.7 |
| SYNC_R1 (34) | 0/3 | 3/3 | 3.6041 | 0.0011851 | 1.8026 | 1.000 | 0.686 | 56.0 |
| SYNC_R2 (66) | 0/3 | 3/3 | 3.9761 | 0.0010127 | 1.9885 | 0.768 | 0.459 | 57.5 |
| SYNC_R4 (130) | 0/3 | 3/3 | **2.0974** | 0.0011067 | **1.0493** | 0.812 | 0.542 | 66.8 |
| SYNC_R8 (258) | 0/3 | 3/3 | 2.9418 | 0.0014141 | 1.4716 | 0.882 | 0.553 | 79.3 |
| SYNC_BROKEN_R8 (258) | 0/3 | 3/3 | 2.8815 | **0.00087893** | **1.4412** | 0.871 | 0.548 | 80.0 |

- **Frozen criteria vs BASELINE** (retention A median< and pass≥; acquisition B median≤ and pass≥; composite both-pass≥ and combined<): `SYNC_R4` and `SYNC_R8` meet all three → SUPPORTED; `SYNC_R1`/`SYNC_R2` fail retention/composite; `SYNC_BROKEN_R8` also meets all three → SUPPORTED.
- **Rank tests:** `rank_monotone_benefit` requires combined nonincreasing R1→R8; R1 1.8026 < R2 1.9885 violates it → `H16_RANK_NOT_MONOTONE`. `any_rank_supported` true → `H16_RANK_ANY_SUPPORTED`. Overall requires both → `H16_RANK_SWEEP_V1_NOT_SUPPORTED`.
- **Interpretation:** with more phases the injection has more capacity, and ranks 4–8 do improve combined error over the baseline in this seed set (rank4 best), but the benefit is not monotone in rank and the phase-broken rank-8 control is at least as good as the real rank-8 oscillator - so the gain tracks injection width/capacity, not phase coherence. TaskA is still never retained. This is consistent with v10/v18. Toy proxy only; broad H16/R18/final targets NOT_VERIFIED.
- **Next hypotheses:** rank sweep with matched active capacity but random fixed projection at each rank; injection into readout vs state; rank×task difficulty grid; phase-locking predictor in tasks where phase carries information.

## Verification and limits

Independent verifier `h16v19_verify_v3.py`: **PASS 6/6**. Pre-run manifest10 text hashes+dataset SHA256 `7f56fa6f8cf6558fa944402ad11190366b6b5ea047f3c6940e64682c5d709e9b`; archive37 files / 440,376 bytes full hashes (data1, records18, checkpoints18); 18-run grid all `ok`; full replay all18 from the same wiring matches state dicts, metrics and diagnostics max diff0; params (196/230/262/326/454), n_phase asserts, summary, rank tests, verdicts and ledger(18 new, prior2780, cumulative2798) recomputed. Preserved failure: `attempt1_verify_error.txt` (`len(runs)==15` literal; v2 fixed only that). Limits: synthetic shared-basis order_easy/static two-task quadratic proxy, torch core width14 horizon6, oscillator ranks 1/2/4/8 (34–258 sync parameters), phase-broken control at rank8, 6 arms×3 fresh seeds, 5,000 sequential updates, 6 parallel CPU workers; single-neuron ablation/boundary and phase proxies only; verifier replays full training trajectories and asserts wiring; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
