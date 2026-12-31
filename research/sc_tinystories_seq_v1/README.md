# Separate ingestion/autonomous W on fresh24MiB TinyStories full epoch

Study `sc_tinystories_seq_v1` (2026-12-31). Larger-language-budget validation of
the SC-AB10/SC-AB07 separate-W derived direction, using the existing fresh
nextnext128MiB chunk (global bytes256-384MiB, sha256 `0e73be72...`), train24MiB
= 25,165,824 windows, full epoch batch4096×6144 updates, val/test eval8192;
frozen `arc/core.py` untouched (hash verified).

## Protocol (2 paired seeds0,1; full epoch)

- Same data/vocab16/context8/simplex15 15-bit output codebook, prep4, sigma2
  `0.125*15*0.5=0.9375`, AdamW wd0.01 clip1.0, fixed lr1e-3->1e-4 (no test-set
  selection; no separate lr sweep on these small widths).
- `packed_w128`: pure Original ARC one-shot packed 8×4-bit context at coords0..31,
  horizon19, width128, params16,384, MAC311,296/prediction.
- `seq_single_w128`: derived sequential prestate fixed B[N,4] ingestion of8
  tokens via W, then prep4+15 readout autonomous steps (27 transitions), one
  shared W, params16,384, MAC446,464.
- `seq_sep_w90`: same sequential interface with separate W_ing (8 token steps)
  and W_auto (prep4+15 readout steps); width90, **params16,200** (slightly less
  than packed), **MAC221,580 = 0.712x packed**.
- `seq_sep_w128`: same with width128, params32,768, MAC446,464.
- Fixed 2 seeds (0,1), 8 runs total; wall ~95-123s/run on RTX3080 Laptop GPU.
  `verify_seq_ts.py` 8/8 PASS.

## Results (mean over seeds0,1; test eval8192)

| variant | width | params | MAC/pred | val token/BPC | test token | test BPC | wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| packed_w128 (control) | 128 | 16,384 | 311,296 | 0.608643 / 1.799191 | 0.609009 ±0.001208 | 1.778303 ±0.001548 | 95.2 |
| seq_single_w128 | 128 | 16,384 | 446,464 | 0.594360 / 1.887395 | 0.590820 ±0.003280 | 1.849549 ±0.015690 | 123.2 |
| **seq_sep_w90** | **90** | **16,200** | **221,580** | **0.616882 / 1.752948** | **0.614441 ±0.000432** | **1.737239 ±0.000395** | 117.1 |
| **seq_sep_w128** | 128 | 32,768 | 446,464 | **0.645203 / 1.620801** | **0.643433 ±0.001899** | **1.599125 ±0.006789** | 122.5 |

- **Phase-separated W is the active ingredient**: single-W sequential is worse
  than packed on both metrics for both seeds (token -1.82pt, BPC +0.0712);
  separate-W w90 beats packed on token+BPC **2/2 seeds** (+0.54pt / -0.0411
  BPC) with fewer params and0.712x MAC. Separate-W w128 beats packed **2/2**
  by +3.44pt / -0.1792 BPC, but uses2x params and1.43x MAC.
- **Budget tradeoff**: w128 vs w90 gains +2.90pt/-0.1381 BPC at ~2.02x
  params/2.02x MAC; w90 is the efficient matched-parameter point.
- **Not solved / limits**: all widths≤128 remain far below full-width ARC1024
  EMA.995 `0.7053/1.2625`, matched TF `0.7024/1.2294`, and context8-majority
  token `0.7203`; only2 seeds, fixed untuned lr, derived sequential interface
  (not Original ARC); despite lower analytic MAC, wall latency is ~23% slower
  than packed (117 vs95s) because of sequential Python/graph overhead -> no
  speed win. Larger widths/seeds/tuned budgets and frontier comparison remain.
