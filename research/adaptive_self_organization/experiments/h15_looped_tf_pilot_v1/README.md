# H15/R16 matched Looped-Transformer pilot v1

Status: **COMPLETE — verdict `H15_PILOT_ARC_PARAM_EFFICIENT_NOT_SUPPORTED`; verifier v2 PASS 6/6.** New learning attempts **6**; ledger **1,343/2000** (remaining 657).

- [analysis.json](analysis.json), [runs.csv](runs.csv), [h15_manifest.json](h15_manifest.json), [archive_manifest.csv](archive_manifest.csv) (13 files / 227,301 bytes), [verification.json](verification.json), [attempt1_error.txt](attempt1_error.txt)
- Prereg: [`../../preregistration/H15_LOOPED_TRANSFORMER_PILOT_V1.md`](../../preregistration/H15_LOOPED_TRANSFORMER_PILOT_V1.md)
- Report: [`../../reports/H15_LOOPED_TF_PILOT_V1.md`](../../reports/H15_LOOPED_TF_PILOT_V1.md)

## Design

Fresh data seed 2026123000, fresh model seeds 2026123001–3003, width 14, horizon 6, polynomial task `[0.5u²,0.5uv,0.5u³]`, 6000 updates, batch32, Adam lr0.001, clip1.0, single CPU thread. Models: ARC_A2_K1 (308 params, dense MAC/ex 1,176) vs minimal Looped Transformer (N=14 tokens, d_model=4, one shared attention+MLP block looped 6 times, 241 params, estimated dense MAC/ex 17,820). Pre-run manifest froze 9 text files + dataset SHA256 `d9722cfb…`. Attempt1 failed after 3 ARC runs on a column-indexing bug for 3-output TF; preserved; v1 scripts unchanged; v2 runner reused the 3 ARC records and trained 3 TF runs (total 6 attempts).

## Results

| Model | Test pass | Median test mean NMSE | Params | Est. MAC/ex | Median CPU s |
|---|---:|---:|---:|---:|---:|
| ARC_A2_K1 | **3/3** | **0.0000945** | 308 | 1,176 | 3.281 |
| LOOPED_TF | 0/3 | 0.094293 | **241** | 17,820 | 40.047 |

Predeclared criteria: ARC pass>=TF true; ARC NMSE<=TF true; ARC params<=TF **false** (308>241) → `H15_PILOT_ARC_PARAM_EFFICIENT_NOT_SUPPORTED`. Quality and measured CPU strongly favor ARC on this task, but the minimal untuned Looped Transformer has fewer parameters and far higher analytic dense MACs; CPU timing is NumPy-vs-PyTorch confounded. No broad architecture-superiority claim; one task/3 seeds/6000 updates/CPU pilot only.

## Verification

`src/h15_verify_v2.py` PASS 6/6: pre-run manifest/dataset hashes, 13-file archive full hash, 6-run grid, checkpoint quality replay max diff 0.0 (ARC and PyTorch TF state dicts), analysis/verdict/ledger recomputation. `h15_runner.py`/`h15_verify.py` v1 SCRIPTS left unchanged and fail artifact preserved.
