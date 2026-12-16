# H08/R07 autonomous multi-task basis transfer probe v3 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H08_AUTONOMOUS_BASIS_V3.md`; experiment: `../experiments/h08_autonomous_basis_v3/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H08_V3_TRANSFER_SUPPORTED` (narrow operational probe only; broad H08/R07 remains **NOT_VERIFIED**); verifier PASS 6/6; new attempts 15; ledger 1,751/2000 (remaining 249).

Fresh data seed 2026125800, model seeds 2026125801–5803; width14 K1 A2 horizon6; task-channel input extension fixed readout; 5 groups×3 seeds=15 runs all `ok`. Latent primitives only for generating composite targets: quadratic P `[0.5u²,0.5v²,0.5uv]`; disjoint nonpolynomial Q `[0.5sin(πu),0.5|v|,0.5u/(1+v²)]`; M1/M2/M3 invertible mixers; P_task1/P_task2 pretrain, P_task3 held-out, Q_task1/Q_task2 disjoint pretrain. No basis targets supplied.

| Group | Runs | Test pass | Median final test mean NMSE | Note |
|---|---:|---:|---:|---|
| shared_pretrain (P1+P2, 5000) | 3 | 3/3 all tasks | 0.002118 | joint multi-task |
| disjoint_pretrain (Q1+Q2, 5000) | 3 | 0/3 all tasks | 0.008241 | each seed passes 1 of 2 Q tasks; none both |
| shared_finetune (P_task3, 1000) | 3 | 3/3 | 0.002656 | held-out composite |
| disjoint_finetune (P_task3, 1000) | 3 | 0/3 | 0.01303 | disjoint control |
| scratch@1000 captured | 3 | 1/3 | 0.02104 | equal 1000 stage budget |
| scratch final@6000 | 3 | 3/3 | 0.000212 | equal 6000 total budget |

- Paired ratios: shared/scratch1000 `[.1077,.8707,.1262]` median .1262 (3/3<1); shared/disjoint `[.2294,.1295,.2039]` median .2039 (3/3<1). Prereg criteria all true (shared pass3≥scratch1000 pass1; both median/≥2-of-3 ratio criteria; shared pass3≥disjoint0) → **`H08_V3_TRANSFER_SUPPORTED`**.
- v2→v3 improvement: Q disjoint control learned partially (each seed passes one of its two tasks; Q_task1 2/3, Q_task2 1/3; median avg .00824 vs v2 .01901), but no seed passes both, so disjoint control remains weaker than shared P pretraining (which passes 3/3 both tasks). Total-budget scratch final6000 (3/3, .000212) is still far better than shared finetune (.002656), so no total-budget/efficiency claim.
- Limitations: narrow operational multi-task transfer; no unknown primitive count/type/scale discovery, unnamed primitives, independence/equivalence, or circuit-level basis/specialization claim; two tasks, width14, 3 seeds, CPU only. Broad H08/R07/H09/final targets remain NOT_VERIFIED.
- Verifier PASS 6/6: pre-run 8 hashes + dataset SHA `c2fcf0340292b6e380434894b9a309311084d0fdc01830b2c2a4790a83dae954`; 31-file archive/730,608 bytes full hash; 15-run grid/records; replay max abs diff0; verdict/ledger recomputed.
- Preserved failures: freeze stage wrote misnamed `h08b_manifest.json` before training (`attempt1_freeze_manifest_error.txt`); frozen script unchanged and manifest renamed unchanged. Frozen v1 runner crashed on `captured=None` after completing 7 records/checkpoints (`attempt2_runner_error.txt`); v2 reused them and completed remaining8, planned runs15 unchanged.
