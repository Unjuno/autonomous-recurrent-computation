# H16/R18 corrected-control sync+replay v9

Status: **COMPLETE — overall `H16_SYNC_REPLAY_V9_NOT_SUPPORTED` and `H16_SYNC_REPLAY_SPECIFIC_EFFECT_V9_NOT_SUPPORTED`. With genuinely wired controls, the same-capacity NON-synchronous aux also met all frozen criteria (and had the best TaskA profile: 3/3 pass, median .00469044), so the v8 descriptive sync advantage is NOT sync-specific: extra recurrent capacity/path explains it. Sync (A .00474253, B .00536789, combined .00503099) and target-lock (A .0049026 with 2/3 A pass, combined .00589218, lowest forgetting23.7, clock error .2576) also met criteria vs replay-only (.0103285/.0284683/.0188575), while the truly phase-broken arm did not (A .0104375). Independent verifier v3 PASS 6/6 full training replay max diff 0.** New learning attempts **15** (5 arms ×3 fresh seeds); cumulative ledger **2,630** under user-authorized no-fixed-cap phase.

Fresh data seed `2026130100`, model seeds `2026130101–0103`. Same replay protocol as v8: TaskA order-easy `[0.5u,0.5v,0.25(u+v)]` at steps2/4/6, Phase1 A3,000 plain + evaluate, Phase2 B2,500 with TaskA replay (loss 0.5·current+0.5·A). Arms with explicit `ARM_MODULE` mapping and construction-time asserts: `REPLAY_ONLY` (none, reference, params196), `SYNC_REPLAY` (sync), `SYNC_TARGET_LOCK_REPLAY` (sync+clock penalty), `AUX_REPLAY_TRUE` (aux130, params326), `SYNC_BROKEN_REPLAY_TRUE` (permuted observation). Torch core width14/horizon6, batch32 lr.001 clip1, CPU single thread/run6 workers. 15 runs all `ok`.

## Results (medians over 3 seeds)

| Arm (params) | Phase1 A pass | Final A pass | A test mean | Final B pass | B test mean | Combined | Forgetting factor | Order | Target err | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| REPLAY_ONLY (196) | 3/3 | 0/3 | 0.0103285 | 0/3 | 0.0284683 | 0.0188575 | 65.6 | — | — | 82.56 |
| SYNC_REPLAY (326) | 3/3 | 1/3 | 0.00474253 | 1/3 | 0.00536789 | 0.00503099 | 33.3 | 0.848 | 0.498 | 114.83 |
| SYNC_TARGET_LOCK_REPLAY (326) | 3/3 | **2/3** | 0.0049026 | 1/3 | 0.00572505 | 0.00589218 | **23.7** | 0.488 | **0.258** | 117.81 |
| AUX_REPLAY_TRUE (326) | 3/3 | **3/3** | **0.00469044** | 1/3 | 0.0106554 | 0.00715662 | 33.3 | — | — | 97.28 |
| SYNC_BROKEN_REPLAY_TRUE (326) | 3/3 | 0/3 | 0.0104375 | 1/3 | 0.00659457 | 0.00857865 | 45.7 | 0.805 | 0.523 | 112.88 |

- **Frozen criteria vs REPLAY_ONLY** (phase1_A_learned true all; retention A median< and pass≥; acquisition B median≤ and pass≥; composite both-pass≥ and combined<): `SYNC_REPLAY` all true → SUPPORTED; `SYNC_TARGET_LOCK_REPLAY` all true → SUPPORTED; `AUX_REPLAY_TRUE` all true → SUPPORTED; `SYNC_BROKEN_REPLAY_TRUE` retention false → NOT_SUPPORTED.
- **Sync-specific** requires SYNC_REPLAY supported AND AUX and BROKEN both NOT supported; AUX is supported → **`H16_SYNC_REPLAY_SPECIFIC_EFFECT_V9_NOT_SUPPORTED`**; overall **`H16_SYNC_REPLAY_V9_NOT_SUPPORTED`**.
- **Decisive with valid controls:** the aux control now genuinely receives a 130-parameter non-synchronous injection and matches or exceeds sync on TaskA (3/3 pass vs 1/3), while sync lowers TaskB error more than aux. The capacity explanation for the retention gains is therefore supported, and coherent synchronization is not required for the criteria.
- **Target lock** gives the best forgetting factor (23.7) and the lowest clock error (.2576) but also a lower order parameter (.488); its A pass2/3 is the best among sync arms.
- **Preserved failures:** `attempt4_runner_error.txt` (frozen runner crashed at criteria on `summary["BASELINE"]` after writing all 15 records; v2 removed only that extra descriptive block and reused the 15 valid records), `attempt5_label_erratum.txt` (runner_v2 analysis retained V8 verdict-label suffixes; v3 fixed only those labels). Verifier v3 PASS 6/6.
- Toy proxy only; broad H16/R18/final targets NOT_VERIFIED.

## Verification and limits

Independent verifier `h16v9_verify_v3.py`: **PASS 6/6**. Pre-run manifest10 text hashes+dataset SHA256 `2fc6a2afeaf65feaa7c55209cd191d314706694d94346158f8b495dbb33a6a40`; archive31 files / 421,096 bytes full hashes (data1, records15, checkpoints15); 15-run grid all `ok`; full two-phase replay all15 with replay minibatches and Phase1 evaluation matches state dicts/metrics/diagnostics max diff0; params (196/326), summary, criteria, verdicts and ledger(15 new, prior2615, cumulative2630) recomputed. Limits: synthetic shared-basis order-easy/static two-task proxy, torch core width14 horizon6, one 4-phase 130-param oscillator, one 130-param aux MLP, fixed replay count1, 5 arms×3 fresh seeds, 5,500 sequential updates, 6 parallel CPU workers; single-neuron ablation, boundary knockout and phase proxies only; verifier re-asserts wiring; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
