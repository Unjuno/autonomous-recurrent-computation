# H06/R05 shared-model vs duplicated-model multi-task intervention v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H06_MULTITASK_SHARING_V1.md`; experiment: `../experiments/h06_multitask_sharing_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H06_MULTITASK_SHARING_NOT_SUPPORTED`; verifier PASS 6/6; new attempts 9; ledger 1,760/2000 (remaining 240).

Fresh data seed2026125900, model seeds2026125901–5903; two composite tasks from shared quadratic basis `[0.5u²,0.5v²,0.5uv]` with M1/M2; raw2048/512/2048, width14 K1 A2 horizon6, 5000 updates, batch32, CPU single thread. 3 groups×3 seeds=9 runs all `ok`: DEDICATED_A and DEDICATED_B (separate models, 308 params each) vs SHARED_TASK_COND (one task-channel model, 308 params, jointly trained on A+B with equal per-task 5000-update gradient budget).

| Seed | Dedicated A/B test NMSE | Shared A/B test NMSE | Shared/dedicated avg NMSE ratio | Dedicated params / wiring | Shared params / wiring |
|---|---:|---:|---:|---:|---:|
| 2026125901 | 0.000273 / 0.000378 | 0.000885 / 0.000584 | 2.257 | 616 / 92.53 | 308 / 48.57 |
| 2026125902 | 0.000189 / 0.000148 | 0.002339 / 0.000875 | 9.524 | 616 / 91.50 | 308 / 48.16 |
| 2026125903 | 0.000244 / 0.000358 | 0.003380 / 0.001446 | 8.025 | 616 / 92.06 | 308 / 47.40 |

- Prereg criteria:
  1. shared task-test pass count6/6 >= dedicated6/6 true;
  2. median ratio8.025 <=1.25 false; ≥2/3 ratio≤1.25 false (ratios 2.257,9.524,8.025);
  3. shared params308<=616 true; median shared total wiring abs48.16<=92.06 true.
  → **`H06_MULTITASK_SHARING_NOT_SUPPORTED`**.
- Result nuance: literal sharing halves parameter storage and absolute wiring mass while passing both task gates, but in this equal-update budget dedicated duplicates have far lower retained error (median ratio ~8×). The study supports only that a task-conditioned shared model is feasible with lower storage/wiring, not that it preserves quality on these tasks.
- Verifier PASS 6/6: pre-run8 hashes + dataset SHA `801117f408276a7fd87f44b3a2b5a0b6670c37d969bbcaa284c2fd305a7f4803`; 19-file archive/345,451 bytes full hash; 9-run grid/records; quality/params/wiring replay max diff0; per-seed/criteria/verdict/ledger recomputed. No failure occurred.
- Limits: one width14 K1 A2, two shared-basis composite tasks, 3 fresh seeds, 5000 updates, task-channel input extension, CPU only. Task-conditioned model reuse vs literal duplication does not measure build/duplication/movement/transport costs, contention, centralize-vs-decentralize economics, arbitrary task pairs or broad H06/R05/final targets, which remain NOT_VERIFIED.
