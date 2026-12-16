# H08/R07 autonomous multi-task basis transfer probe v2 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H08_AUTONOMOUS_BASIS_V2.md`; experiment: `../experiments/h08_autonomous_basis_v2/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H08_MULTITASK_BASIS_TRANSFER_SUPPORTED` (narrow operational probe only; broad H08/R07 remains **NOT_VERIFIED**); verifier PASS 6/6; new attempts 15; ledger 1,478/2000 (remaining 522).

Fresh data seed 2026124600, model seeds 2026124601–4603; width14 K1 A2 horizon6, 5 groups ×3 seeds =15 runs, all `ok`; fixed task-channel input extension (`x[:,0]=0.5u`, `x[:,1]=0.5v`, `x[:,2+task_id]=0.5`), fixed readout, dense W/c. Latent primitive sets only for data generation: P quadratic `[0.5u²,0.5v²,0.5uv]`; Q disjoint cubic `[0.5u³,0.5v³,0.5uv²]`; three 3×3 invertible mixing matrices M1–M3; P_task1/P_task2 pretrain, P_task3 held-out; Q_task1/Q_task2 disjoint pretrain. No basis-function targets were given.

| Group | Runs | Final test pass | Median final test mean NMSE | Note |
|---|---:|---:|---:|---|
| shared_pretrain (P1+P2, 3000) | 3 | 2/3 all tasks | 0.004250 | joint multi-task, no basis labels |
| disjoint_pretrain (Q1+Q2, 3000) | 3 | 0/3 all tasks | 0.019013 | Q pretrain itself not passing |
| shared_finetune (P_task3, 1000 from shared) | 3 | 2/3 | 0.005489 | held-out composite |
| disjoint_finetune (P_task3, 1000 from disjoint) | 3 | 0/3 | 0.009018 | control pretrain |
| scratch_total (P_task3, 1000 captured) | 3 | 0/3 | 0.030445 | equal 1000-update stage budget |
| scratch_total (P_task3, final 4000) | 3 | 3/3 | 0.001584 | equal 4000-update total budget |

- Paired ratios (same seed): shared/scratch1000 = `[0.2719, 0.1803, 0.1275]` (median 0.1803, 3/3<1); shared/disjoint = `[1.2124, 0.3017, 0.3795]` (median 0.3795, 2/3<1). Prereg criteria: shared pass≥scratch1000 pass true (2≥0); scramble median<1 and ≥2/3 true; disjoint median<1 and ≥2/3 true; shared pass≥disjoint pass true (2≥0) → `H08_MULTITASK_BASIS_TRANSFER_SUPPORTED`.
- Important limits/caveats: this is only a **narrow operational transfer probe**; it does not verify autonomous discovery of unknown primitive count/type/scale, unnamed primitives, basis independence/equivalence, or circuit-level basis/specialization. Moreover disjoint Q pretraining failed to learn its own cubic composite tasks (0/3 all-task pass, median 0.0190), so the shared-vs-disjoint specificity contrast is confounded by task difficulty/optimization; and at equal total 4000 updates scratch final (3/3, median 0.001584) is better than shared_finetune (2/3, 0.005489), so no total-budget or efficiency claim. Retention/forgetting metrics are recorded in external records; description only. No language or final-target claim.
- Verifier PASS 6/6: pre-run 8 hashes + dataset SHA `5899a5e1…`, 31-file archive/714,755 bytes full hash, 15-run grid/records, final/captured/retention checkpoint replay max abs diff 0 (≤1e-10), analysis/verdict/ledger recomputed. Attempt 1 of the frozen v1 runner crashed on `captured=None` after completing 7 records/checkpoints (6 pretrains + first shared_finetune); failure preserved in `attempt1_error.txt`, frozen v1 unchanged, v2 runner verified and reused those 7 and completed the remaining 8; planned completed runs remain 15.
