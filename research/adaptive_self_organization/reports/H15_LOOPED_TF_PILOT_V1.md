# H15/R16 matched Looped-Transformer pilot v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg:
[`../preregistration/H15_LOOPED_TRANSFORMER_PILOT_V1.md`](../preregistration/H15_LOOPED_TRANSFORMER_PILOT_V1.md);
experiment: [`../experiments/h15_looped_tf_pilot_v1/README.md`](../experiments/h15_looped_tf_pilot_v1/README.md);
ledger: [`../HYPOTHESIS_LEDGER.md`](../HYPOTHESIS_LEDGER.md).

## Verdict

**COMPLETE — verifier v2 PASS 6/6; new learning attempts 6; ledger 1,343/2000 (remaining 657).**
Predeclared result: **`H15_PILOT_ARC_PARAM_EFFICIENT_NOT_SUPPORTED`**.
ARC_A2_K1 achieved 3/3 test pass (median final mean test NMSE 0.0000945) vs
LOOPED_TF 0/3 (median 0.094293), but the ARC parameter-efficiency criterion
failed because ARC has 308 parameters vs 241 for the minimal Looped Transformer.

## Results

| Model | Test pass | Median test mean NMSE | Params | Est. dense MAC/ex | Median CPU s | Median wall s |
|---|---:|---:|---:|---:|---:|---:|
| ARC_A2_K1 | **3/3** | **0.0000945** | 308 | 1,176 | 3.281 | 3.402 |
| LOOPED_TF | 0/3 | 0.094293 | **241** | 17,820 | 40.047 | 40.795 |

- Criteria: ARC pass≥TF true; ARC median NMSE≤TF true; ARC params≤TF false → NOT_SUPPORTED under preregistered rule.
- Honest interpretation: on this single small polynomial task ARC learned far better and faster in CPU wall/process time, while the untuned minimal Looped Transformer has fewer parameters but much higher analytic dense MACs and failed the gate. This is not evidence for broad ARC superiority or efficiency; no Transformer/Looped tuning, FLOP matching, Mamba/RWKV/RNN sweep, language or GPU test was done. H15/R16 full comparison remains **NOT_VERIFIED**.

## Verification and preserved failure

- `src/h15_verify_v2.py` PASS 6/6: pre-run manifest 9 text hashes + dataset SHA256 `d9722cfb…`; archive manifest 13 files / 227,301 bytes full hash; 6-run grid/records; checkpoint quality replay (ARC npz and PyTorch TF state dict) max diff 0.0; analysis/verdict/ledger recomputation.
- Attempt 1 stopped after 3 ARC runs due to applying ARC column indices to TF 3-column outputs (`attempt1_error.txt`). Frozen v1 runner/verifier were left unchanged; v2 runner reused existing 3 ARC records and trained only 3 TF runs, keeping total new attempts = 6.

## Limits

One synthetic task, three fresh seeds, 6,000 updates, one CPU thread, minimal untuned baseline; CPU timing implementation-confounded (NumPy vs PyTorch) and not an efficiency gate; no claims of circuit sharing, language, basis, or final performance targets. Remaining learning budget 657/2000.
