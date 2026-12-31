# SC-AB07 enwik8 byte-level language pilot: packed vs sequential ARC

Study `sc_ab07_enwik8_v1` (2026-12-31). Derived sequential-interface test (NOT
claiming Original ARC one-shot; frozen `arc/core.py` untouched and hash checked).

## Data/tokenization (reuses existing enwik8_20m split)

`research/arc_lm/data/enwik8_20m.txt`, raw bytes, same 90/5/5 split as existing
`arc_step_lm_bytes_v1.load_bytes`: 20,000,000 bytes -> train18,000,000 /
val1,000,000 / test1,000,000; vocab256; context8 -> next byte. Evaluation uses
8,192 evenly spaced held-out windows for val/test. Metrics: **bits/byte (BPB)**
= `nats_per_token / ln2`; both reported. Fixed 256-vector binary8 codebook,
Gaussian-codebook NLL with `sigma2=0.5` (no test-set tuning).

Baselines on the same eval8192 windows (`baselines_main.json`):
- unigram mode32: val token0.133667 / smoothed BPB5.075643; test token0.137329
  / smoothed BPB5.134319.
- context8 majority on matched64,000 sampled train windows (seed1; 55,000
  contexts): val token0.214722; test token0.245239.

## Protocol (5 paired seeds, fixed config)

- **packed one-shot**: pure ARC width128 gets 8 bytes ×8 bits =64 bipolar bits
  in initial coords0..63, runs horizon16, reads scalar bits at times8..15,
  nearest-code Gaussian NLL. Params16,384; MAC262,144/prediction.
- **sequential prestate fixed-B**: derived fixed W/phi and fixed B[N,8] identity
  first8 coords; 8 tokens injected one per step via `phi((h+Bx)W^T)`, then
  steps8..15 autonomous, same times8..15/readout. Params16,384; MAC270,336
  (1.031x packed; matched params, near-matched MAC).
- 5 paired seeds0..4, batch64 ×1,000 updates =64,000 training windows
  (512,000 context bytes seen), AdamW cosine lr3e-3->3e-4 wd0.01 clip1.0, FP32
  GPU. Test evaluated only after training; no hyperparameter/test selection.
  This is a small pilot budget, not a matched-to-TinyStories/frontier budget.

## Results (mean ± sd over 5 seeds; `verify_sc_ab07.py` 7/7 PASS)

| variant | val BPB | test BPB | test nats/token | test token acc | test bit MSE | test bit sign acc | wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| packed one-shot | 5.370762 ±0.085683 | 5.344914 ±0.079687 | 3.704812 | **0.134204 ±0.003392** | 0.657363 | 0.749576 | 14.41 |
| seq fixed-B prestate | **5.339571 ±0.020496** | **5.328768 ±0.019438** | **3.693620** | 0.118018 ±0.009456 | 0.657395 | 0.748581 | 12.07 |

- **Mixed/negative**: seq has lower mean test BPB by0.0161 (and lower val BPB
  by0.0312), but paired test-BPB wins are only **2/5** (packed has a high outlier
  seed3 test5.4682); packed wins test token accuracy on **5/5 seeds** (+1.62pt
  mean). Bit MSE/sign acc are essentially tied.
- **Both models fail language baselines**: test BPB ~5.33-5.34 is worse than
  unigram smoothed5.1343; token acc0.134/0.118 is below unigram0.1373 and far
  below context8-majority0.2452. No sequential language advantage is supported.
- No accuracy claim beyond this 64k-window enwik8 byte pilot; larger training
  budgets and matched Transformer/step-LM references remain future work.

## SC-AB07 separate ingestion/autonomous W extension (`run_sc_ab07_sep.py`)

Tests the SC-AB10 positive direction on the same enwik8 byte protocol
(1000 updates batch64, 5 paired seeds, same split/eval/codebook): W for the 8
ingestion token steps and separate W2 for the 8 autonomous readout steps
(`seq_sep`), plus matched-parameter width90 (`params16,200` vs baseline16,384)
and periodic2 W. `verify_sc_ab07_sep.py` 6/6 PASS.

| variant | params | MAC/pred | val BPB | test BPB | test nats/token | test token acc | wins vs packed (BPB/token) | wins vs seq-single (BPB/token) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| packed reference | 16,384 | 262,144 | 5.370762 | 5.344914 | 3.704812 | 0.134204 | — | — |
| seq single-W reference | 16,384 | 270,336 | 5.339571 | 5.328768 | 3.693620 | 0.118018 | 2/5 BPB, 0/5 tok | — |
| **seq_sep_w90** | **16,200** | **135,360** | **5.178058 ±0.023483** | **5.164737 ±0.028440** | **3.579923** | **0.152002 ±0.012802** | **5/5 BPB, 5/5 tok** | **5/5 BPB, 5/5 tok** |
| seq_sep_w128 | 32,768 | 270,336 | 5.184351 | 5.170974 | 3.584246 | 0.142773 | 5/5 BPB, 4/5 tok | 5/5 BPB, 5/5 tok |
| seq_periodic2_w128 | 32,768 | 270,336 | 5.265413 | 5.264111 | 3.648804 | 0.136328 | 4/5 BPB, 3/5 tok | 5/5 BPB, 4/5 tok |

- **Positive derived result**: separate ingestion/autonomous W at width90 uses
  slightly fewer params than the packed/seq baselines (16,200 vs16,384) and
  only **51.6% of packed MAC** (135,360 vs262,144), yet beats packed on BPB and
  token accuracy **5/5 seeds** and beats sequential single-W **5/5 on both**
  (test BPB5.1647 vs5.3449/5.3288; token0.1520 vs0.1342/0.1180). Width128
  separate-W also beats packed BPB5/5/token4/5 at 2x params.
- At 1000 updates w90 test BPB5.1647 remained +0.0304 worse than unigram
  smoothed BPB5.1343 (though token0.1520 exceeded unigram0.1373), and
  context8-majority token0.2452 was far above. Follow-up budget test below.

## SC-AB07 2000-update (2k) budget comparison (`verify_sc_ab07_bud2k.py` 6/6 PASS)

Same enwik8_20m split/eval/protocol, 5 paired seeds, batch64 ×2000 updates.
`sc_ab07_bud2k_*` and `sc_ab07_sep_bud2k_*` receipts.

| variant | params | MAC/pred | val BPB | test BPB | test nats/token | test token acc | wins vs packed BPB/tok | wins vs seq-single BPB/tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| packed | 16,384 | 262,144 | 5.158282±.040403 | 5.118328±.042738 | 3.547755 | 0.169238±.004712 | — | — |
| seq single | 16,384 | 270,336 | 5.125823±.026643 | 5.109743±.021541 | 3.541804 | 0.169019±.011399 | BPB? split/close | — |
| **seq_sep_w90** | **16,200** | **135,360** | **4.956159±.026176** | **4.942372±.020814** | **3.425791** | **0.189966±.010877** | **5/5,5/5** | **5/5,5/5** |
| seq_sep_w128 | 32,768 | 270,336 | 4.963772±.038579 | 4.935308±.039700 | 3.420895 | 0.184863±.018762 | 5/5,3/5 | 5/5,3/5 |
| seq_periodic2_w128 | 32,768 | 270,336 | 5.059766±.011718 | 5.032003±.017313 | 3.487918 | 0.172974±.003686 | 5/5,4/5 | 5/5,4/5 |

- **Budget scaling works for separate-W**: w90 improves from1k test BPB
  5.164737/token0.152002 to2k **4.942372/0.189966** (-0.2224 BPB, +3.80pt).
  It now **beats unigram smoothed BPB5.134319 and unigram token0.137329**, while
  still far below context8-majority token0.245239. It beats packed and
  seq-single on both metrics 5/5 seeds with params16,200<16,384 and MAC135,360
  =0.516x packed (135,360 vs262,144).
- w128 separate-W has slightly lower mean BPB4.935308 but lower token0.184863
  and2x params; periodic2 is weaker. Single-W sequential is essentially tied
  with packed (mean BPB slightly lower5.1097 vs5.1183, token0.1690 vs0.1692)
  without matched-pair dominance; separate-W is the clear gain.
- Still a derived small-byte-language pilot (64k→128k training windows, width
  <=128, no frontier/matched step-LM reference beyond baselines), not Original
  ARC and not solved.
