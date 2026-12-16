# H15/R16/R17 tuned LSTM width-scaling multi-task pilot v1

Status: **COMPLETE — `H15_TUNED_LSTMSCALE_ARC_QUALITY_NOT_SUPPORTED`, `H15_TUNED_LSTMSCALE_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`; independent verifier PASS 6/6.** New learning attempts **72**; ledger **1,853/2,000** (remaining 147).

Fresh data seed 2026126200, model seeds 2026126201–6203. Two synthetic tasks from raw uniform[-1,1]^2 points (train 2048, validation 512, test 2048): polynomial targets `[0.5u², 0.5uv, 0.5u³]` and nonpolynomial targets `[0.5sin(πu), 0.5|v|, 0.5u/(1+v²)]`, input horizon 6, active output times 1/3/5, 6000 updates, batch 32, clip 1.0, gate all-output NMSE ≤ 0.01, CPU single thread. Models (12 configurations × 2 tasks × 3 seeds = 72 runs, all `ok`):

- `ARC_N14` / `ARC_N28` / `ARC_N56`: fixed-state ARC K1 A2 widths 14/28/56, lr 0.001, params 308/1008/3584, analytic dense MAC/example 1,176/4,704/18,816.
- `LSTM_H{8,16,32}_LR{0003,0010,0030}`: `LSTMBaseline` hidden 8/16/32, LR candidates {0.0003, 0.001, 0.003}, params 393/1297/4641, analytic MAC/example 1,947/6,963/26,211. LR selected on validation only per task and hidden width: highest validation pass count (n/3), lower median validation mean NMSE, then fixed LR order 0003/0010/0030.

Validation-selected LSTM models: polynomial H8/H16 → LR0030, H32 → LR0010; nonpolynomial H8/H16/H32 → LR0030.

## Final test results (medians over 3 seeds; test pass count/3)

| Task | Model | Params | MAC/ex | Pass | Median test mean NMSE | Median CPU s |
|---|---|---:|---:|---:|---:|---:|
| polynomial | ARC_N14 | 308 | 1,176 | 3/3 | 0.00012154 | 3.41 |
| polynomial | ARC_N28 | 1,008 | 4,704 | 3/3 | 0.00014855 | 4.25 |
| polynomial | ARC_N56 | 3,584 | 18,816 | 3/3 | 0.00010614 | 5.66 |
| polynomial | LSTM_H8_LR0030 (selected) | 393 | 1,947 | 3/3 | 0.00036309 | 7.72 |
| polynomial | LSTM_H16_LR0030 (selected) | 1,297 | 6,963 | 3/3 | 0.00016223 | 8.03 |
| polynomial | LSTM_H32_LR0010 (selected) | 4,641 | 26,211 | 3/3 | 0.00013679 | 8.66 |
| nonpolynomial | ARC_N14 | 308 | 1,176 | 3/3 | 0.00192041 | 3.61 |
| nonpolynomial | ARC_N28 | 1,008 | 4,704 | 3/3 | 0.00112033 | 4.44 |
| nonpolynomial | ARC_N56 | 3,584 | 18,816 | 3/3 | 0.00103803 | 5.94 |
| nonpolynomial | LSTM_H8_LR0030 (selected) | 393 | 1,947 | 3/3 | 0.00252257 | 7.73 |
| nonpolynomial | LSTM_H16_LR0030 (selected) | 1,297 | 6,963 | 3/3 | 0.00073047 | 7.97 |
| nonpolynomial | LSTM_H32_LR0030 (selected) | 4,641 | 26,211 | 3/3 | 0.00049973 | 8.64 |

All 72 runs passed validation 3/3 (where selected; full LR-candidate results are in `analysis.json`/external records). Largest-scale matched comparison ARC_N56 vs validation-selected LSTM_H32:

- **Polynomial:** both 3/3; ARC_N56 median 0.00010614 ≤ LSTM_H32_LR0010 0.00013679; ARC params 3,584 ≤ 4,641 and MAC 18,816 ≤ 26,211 → quality true, param/MAC efficiency true.
- **Nonpolynomial:** both 3/3; ARC_N56 median 0.00103803 > LSTM_H32_LR0030 0.00049973; params/MAC smaller but quality criterion false → quality false, param/MAC efficiency false.
- Overall preregistered criteria require both tasks: quality **NOT_SUPPORTED**, param/MAC efficiency **NOT_SUPPORTED**. The mixed result means ARC_N56 beat the validation-selected LSTM_H32 on polynomial NMSE/resources, but lost on nonpolynomial NMSE despite lower parameter count and analytic MAC.

Descriptive 3-point width scaling (validation-selected LSTM per width; 3 points only, no scaling-law claim): ARC params range 308–3,584 and MAC 1,176–18,816 (11.64× params, 16× MAC). Median test NMSE ranges: polynomial ARC 0.0001061–0.0001486 (slope log NMSE vs log params −0.058), LSTM 0.0001368–0.0003631 (slope −0.392); nonpolynomial ARC 0.001038–0.001920 (slope −0.248), LSTM 0.0004997–0.0025226 (slope −0.652). Polynomial ARC NMSE is non-monotone (N28 worse than N14/N56); LSTM improves monotonically with width on both tasks. CPU time is NumPy/ARC vs PyTorch/LSTM implementation-specific and confounded.

## Verification and limits

Independent verifier `h15lsc_verify.py`: PASS 6/6. Pre-run manifest 9 text files + dataset raw SHA256 `34596016c8b739507c3983cbccef6cb5bf20f069dd1edae5bff52a8e901f9989`; archive 145 files / 1,388,533 bytes full-hash checked; 72-run grid/records all `ok`; replay of all checkpoints reproduces validation/test NMSE with max abs diff 0 (≤1e-6), params/MAC/quality flags; summary, validation-only selections, criteria, descriptive scaling, verdicts and ledger (72 new, cumulative 1,853/2,000) recomputed. Limits: two synthetic tasks, 3 fresh seeds, 6000 updates, LSTM widths 8/16/32 with 3-point LR grid, ARC widths 14/28/56 fixed lr, CPU/implementation-confounded timing; no Transformer/Mamba/RWKV/S6/multi-width Transformer scaling, language, KV-cache, theorem, broad H15/R16/R17 or final-target claim.
