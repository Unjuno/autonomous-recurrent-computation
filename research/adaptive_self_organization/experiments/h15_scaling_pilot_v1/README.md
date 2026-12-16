# H15/R16/R17 scaling pilot v1

Status: **COMPLETE — verdict `H15_SCALING_ARC_PARAM_EFFICIENT_NOT_SUPPORTED`; verifier PASS 6/6.** New learning attempts **9**; ledger **1,352/2000** (remaining 648).

- [analysis.json](analysis.json), [runs.csv](runs.csv), [h15_scaling_manifest.json](h15_scaling_manifest.json), [archive_manifest.csv](archive_manifest.csv) (19 files / 268,570 bytes), [verification.json](verification.json)
- Prereg: [`../../preregistration/H15_SCALING_PILOT_V1.md`](../../preregistration/H15_SCALING_PILOT_V1.md)
- Report: [`../../reports/H15_SCALING_PILOT_V1.md`](../../reports/H15_SCALING_PILOT_V1.md)

Fresh data seed 2026123100, model seeds 2026123101–3103, polynomial task `[0.5u²,0.5uv,0.5u³]`, horizon 6, 6000 updates, batch32, lr0.001, clip1.0, CPU single thread. Models: ARC_N14 (308 params, MAC/ex 1,176), ARC_N28 (1,008 params, MAC/ex 4,704), LOOPED_TF_N28_D8 (N=28 tokens, d_model=8, mlp=16, 849 params, est. MAC/ex 141,144).

| Model | Test pass | Median test mean NMSE | Params | Est. MAC/ex | CPU s |
|---|---:|---:|---:|---:|---:|
| ARC_N14 | 3/3 | 0.0002487 | 308 | 1,176 | 3.297 |
| ARC_N28 | 3/3 | 0.0002888 | 1,008 | 4,704 | 4.016 |
| LOOPED_TF_N28_D8 | 3/3 | 0.0024726 | **849** | 141,144 | 52.922 |

Criteria: ARC_N28 pass≥TF true; ARC_N28 NMSE≤TF true; ARC_N28 params≤TF **false** (1008>849) → `H15_SCALING_ARC_PARAM_EFFICIENT_NOT_SUPPORTED`. ARC width scaling N14→N28: params ×3.273, MAC ×4, median test mean NMSE ×1.161, CPU ×1.218 (descriptive only). Verifier PASS 6/6 (9 pre-run text hashes+dataset SHA `537ac98b…`, 19-file archive hash, 9 records, ARC/TF checkpoint replay max diff 0.0, analysis/verdict/ledger). One-task 3-seed pilot, minimal untuned TF; no broad H15/R16/R17 scaling-law claim.
