# H15/R16/R17 tuned LSTM width-scaling multi-task pilot v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H15_TUNED_LSTM_SCALING_V1.md`; experiment: `../experiments/h15_tuned_lstm_scaling_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H15_TUNED_LSTMSCALE_ARC_QUALITY_NOT_SUPPORTED` and `H15_TUNED_LSTMSCALE_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`; independent verifier PASS 6/6; new attempts 72; ledger 1,853/2,000 (remaining 147).

Fresh data seed 2026126200, model seeds 2026126201–6203. Two synthetic tasks from raw uniform[-1,1]^2 points (train 2048/validation 512/test 2048): polynomial `[0.5u²,0.5uv,0.5u³]` and nonpolynomial `[0.5sin(πu),0.5|v|,0.5u/(1+v²)]`; horizon 6, active outputs 1/3/5, 6000 updates, batch 32, clip 1.0, gate all-output NMSE ≤ 0.01, CPU single thread. 12 model configurations × 2 tasks × 3 seeds = 72 runs all `ok`.

- ARC fixed-state K1 A2 widths 14/28/56, lr 0.001: params 308/1008/3584, analytic MAC/example 1,176/4,704/18,816.
- LSTM `LSTMBaseline` hidden 8/16/32 × LR {0.0003,0.001,0.003}: params 393/1297/4641, analytic MAC/example 1,947/6,963/26,211. Validation-only LR selection per task/width: highest final validation pass count, lower median validation mean NMSE, then fixed LR order.
  - Selected polynomial: H8 LR0030, H16 LR0030, H32 LR0010.
  - Selected nonpolynomial: H8 LR0030, H16 LR0030, H32 LR0030.

## Results (medians over 3 seeds)

| Task | Model | Params | MAC/example | Test pass | Median test mean NMSE | Median CPU s |
|---|---|---:|---:|---:|---:|---:|
| polynomial | ARC_N14 | 308 | 1,176 | 3/3 | 0.000121540 | 3.41 |
| polynomial | ARC_N28 | 1,008 | 4,704 | 3/3 | 0.000148551 | 4.25 |
| polynomial | ARC_N56 | 3,584 | 18,816 | 3/3 | 0.000106144 | 5.66 |
| polynomial | LSTM_H8_LR0030 (selected) | 393 | 1,947 | 3/3 | 0.000363085 | 7.72 |
| polynomial | LSTM_H16_LR0030 (selected) | 1,297 | 6,963 | 3/3 | 0.000162229 | 8.03 |
| polynomial | LSTM_H32_LR0010 (selected) | 4,641 | 26,211 | 3/3 | 0.000136791 | 8.66 |
| nonpolynomial | ARC_N14 | 308 | 1,176 | 3/3 | 0.001920411 | 3.61 |
| nonpolynomial | ARC_N28 | 1,008 | 4,704 | 3/3 | 0.001120326 | 4.44 |
| nonpolynomial | ARC_N56 | 3,584 | 18,816 | 3/3 | 0.001038032 | 5.94 |
| nonpolynomial | LSTM_H8_LR0030 (selected) | 393 | 1,947 | 3/3 | 0.002522574 | 7.73 |
| nonpolynomial | LSTM_H16_LR0030 (selected) | 1,297 | 6,963 | 3/3 | 0.000730468 | 7.97 |
| nonpolynomial | LSTM_H32_LR0030 (selected) | 4,641 | 26,211 | 3/3 | 0.000499734 | 8.64 |

All full LR-candidate summaries are in `analysis.json` and external records (some non-selected LR/task combos failed the validation gate, notably nonpolynomial H8 LR0003/LR0010, H16 LR0003, H32 LR0003; the selected models all passed 3/3).

## Largest-scale criterion and interpretation

Preregistered largest-scale comparison ARC_N56 vs validation-selected LSTM_H32 per task:

- **Polynomial:** ARC_N56 3/3 and 0.000106144 ≤ LSTM_H32_LR0010 0.000136791; ARC params 3,584 ≤ 4,641 and MAC 18,816 ≤ 26,211 → quality true, param/MAC efficiency true.
- **Nonpolynomial:** ARC_N56 3/3 and 0.001038032 > LSTM_H32_LR0030 0.000499734; params/MAC smaller but quality criterion false → quality false, param/MAC efficiency false.
- Overall requires both tasks → `H15_TUNED_LSTMSCALE_ARC_QUALITY_NOT_SUPPORTED`, `H15_TUNED_LSTMSCALE_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`.
- Mixed finding: on polynomial, ARC_N56 beat validation-tuned LSTM_H32 in both median NMSE and parameter/MAC counts; on nonpolynomial, LSTM_H32_LR0030 achieved lower median NMSE than ARC_N56 despite more params/MAC. This does not support broad H15/R16 resource-efficiency superiority.

## Descriptive width scaling (3 points only; no scaling-law claim)

| Task | Family | Params range | MAC range | NMSE range | Slope log NMSE vs log params | Slope vs log MAC |
|---|---|---:|---:|---:|---:|---:|
| polynomial | ARC | 308–3,584 | 1,176–18,816 | 0.0001061–0.0001486 | −0.0576 | −0.0489 |
| polynomial | LSTM selected | 393–4,641 | 1,947–26,211 | 0.0001368–0.0003631 | −0.3924 | −0.3738 |
| nonpolynomial | ARC | 308–3,584 | 1,176–18,816 | 0.0010380–0.0019204 | −0.2485 | −0.2219 |
| nonpolynomial | LSTM selected | 393–4,641 | 1,947–26,211 | 0.0004997–0.0025226 | −0.6517 | −0.6204 |

ARC params grow 11.64× and MAC 16× across 3 widths; LSTM params 11.81× and MAC 13.46×. Median test NMSE is non-monotone for ARC polynomial (N28 worse than N14 and N56), while validation-selected LSTM improves monotonically with width on both tasks. CPU time increases 1.12–1.66× across widths but mixes NumPy/ARC and PyTorch/LSTM implementations and is confounded, not an efficiency conclusion.

## Verification and artifacts

- Independent verifier `src/h15lsc_verify.py`: **PASS 6/6** (`experiments/h15_tuned_lstm_scaling_v1/verification.json`): 9 pre-run text hashes + dataset SHA256 `34596016c8b739507c3983cbccef6cb5bf20f069dd1edae5bff52a8e901f9989`; archive `archive_manifest.csv` 145 files / 1,388,533 bytes full hashes; expected 72-run grid and records; checkpoint replay max NMSE difference 0 (≤1e-6) and params/MAC/quality flag agreement; recomputation of summary, validation-only selections, criteria, descriptive scaling, verdicts and ledger (72 new, prior 1,781, cumulative 1,853/2,000).
- Code: `src/h15lsc_freeze.py`, `src/h15lsc_runner.py`, `src/h15lsc_archive_manifest.py`, `src/h15lsc_verify.py`; config `configs/h15_tuned_lstm_scaling_v1.json`; prereg `preregistration/H15_TUNED_LSTM_SCALING_V1.md`; experiment `experiments/h15_tuned_lstm_scaling_v1/`; external archive `~/ARC_Library/ARC_AOS_h15_tuned_lstm_scaling_v1` (145 files, manifest committed).
- Limits: two synthetic tasks, 3 fresh seeds, 6000 updates, LSTM widths 8/16/32 and 3 LR candidates, ARC widths 14/28/56 fixed lr, CPU/implementation-confounded timing. No Transformer/Mamba/RWKV/S6/multi-width Transformer scaling, language/KV-cache, theorem, broad H15/R16/R17 or final-target verification.
