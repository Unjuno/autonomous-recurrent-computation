# H16/R18 corrected-control sync+replay v9 — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H16_SYNC_REPLAY_V9.md`; experiment: `../experiments/h16_sync_replay_v9/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H16_SYNC_REPLAY_V9_NOT_SUPPORTED`** and **`H16_SYNC_REPLAY_SPECIFIC_EFFECT_V9_NOT_SUPPORTED`**. With correctly wired controls, `AUX_REPLAY_TRUE` (same-capacity non-synchronous aux) also satisfied every frozen criterion and had the best TaskA profile (3/3 pass, median .00469), so the retention improvement is explained by added recurrent capacity/path rather than synchronization. Sync and target-lock also met criteria vs replay-only; the truly phase-broken arm did not. Independent verifier v3 PASS6/6 full replay max diff0; new attempts15; cumulative ledger2,630.

Fresh data seed2026130100, model seeds2026130101–0103. Replay protocol as v8 (Phase1 A3,000 plain + eval; Phase2 B2,500 with A replay 0.5/0.5). Arms with explicit ARM_MODULE mapping and asserts: REPLAY_ONLY (196), SYNC_REPLAY, SYNC_TARGET_LOCK_REPLAY, AUX_REPLAY_TRUE (aux130), SYNC_BROKEN_REPLAY_TRUE.15 runs all ok.

## Results (medians over3 seeds)

| Arm (params) | P1 A pass | Final A pass | A mean | B pass | B mean | Combined | Forgetting | Order | Target err | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| REPLAY_ONLY (196) | 3/3 | 0/3 | 0.0103285 | 0/3 | 0.0284683 | 0.0188575 | 65.6 | — | — | 82.56 |
| SYNC_REPLAY (326) | 3/3 | 1/3 | 0.00474253 | 1/3 | 0.00536789 | 0.00503099 | 33.3 | 0.848 | 0.498 | 114.83 |
| SYNC_TARGET_LOCK_REPLAY (326) | 3/3 | **2/3** | 0.0049026 | 1/3 | 0.00572505 | 0.00589218 | **23.7** | 0.488 | **0.258** | 117.81 |
| AUX_REPLAY_TRUE (326) | 3/3 | **3/3** | **0.00469044** | 1/3 | 0.0106554 | 0.00715662 | 33.3 | — | — | 97.28 |
| SYNC_BROKEN_REPLAY_TRUE (326) | 3/3 | 0/3 | 0.0104375 | 1/3 | 0.00659457 | 0.00857865 | 45.7 | 0.805 | 0.523 | 112.88 |

- Criteria vs REPLAY_ONLY: SYNC_REPLAY, SYNC_TARGET_LOCK_REPLAY and AUX_REPLAY_TRUE meet all four; SYNC_BROKEN fails retention. Sync-specific (SYNC_REPLAY supported, AUX and BROKEN not) fails because AUX is supported → NOT_SUPPORTED; overall NOT_SUPPORTED.
- **Interpretation:** with valid controls, the sync gains are matched by an equal-capacity non-synchronous auxiliary path (aux even passes TaskA on all seeds), so capacity, not coherent synchronization, explains the retention/composite improvements. Phase-broken being unsupported while aux is supported argues the gain is not from phase coherence either; it is the extra recurrent injection path. Target-lock's low forgetting (23.7) and clock error (.258) are descriptive, paired with lower order and no sync-specific support.
- **Preserved failures:** frozen runner crashed at criteria (`summary["BASELINE"]` absent) after all records were written (`attempt4_runner_error.txt`; v2 removed only the extra block and reused records); runner_v2 labels kept V8 suffixes (`attempt5_label_erratum.txt`; v3 fixed labels only). Verifier v3 PASS6/6.
- Toy proxy only; broad H16/R18/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h16v9_verify_v3.py`: **PASS 6/6** (`experiments/h16_sync_replay_v9/verification.json`):10 pre-run text hashes + dataset SHA256 `2fc6a2afeaf65feaa7c55209cd191d314706694d94346158f8b495dbb33a6a40`; archive31 files/421,096 bytes full hashes;15-run grid all ok; full replay all15 matches state dicts/metrics/diagnostics max diff0; params, summary, criteria, verdicts, ledger(15 new,prior2615,cumulative2630) recomputed.
- Code: `src/h16v9_freeze.py`, `src/h16v9_runner.py`, `src/h16v9_runner_v2.py`, `src/h16v9_runner_v3.py`, `src/h16v9_archive_manifest.py`, `src/h16v9_verify.py`, `src/h16v9_verify_v2.py`, `src/h16v9_verify_v3.py`, reused frozen `src/h16_sync_model.py`/`src/h16_sync_model_v5.py`/`src/h10_arc_jepa_v2_model.py`; config `configs/h16_sync_replay_v9.json`; prereg `preregistration/H16_SYNC_REPLAY_V9.md`; experiment `experiments/h16_sync_replay_v9/`; external archive `~/ARC_Library/ARC_AOS_h16_sync_replay_v9`.
- Limits: synthetic shared-basis order-easy/static two-task proxy, torch core width14 horizon6, one 4-phase 130-param oscillator, one 130-param aux MLP, fixed replay count1, 5 arms×3 fresh seeds, 5,500 sequential updates, 6 parallel CPU workers; single-neuron ablation, boundary knockout and phase proxies only; verifier re-asserts wiring; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
