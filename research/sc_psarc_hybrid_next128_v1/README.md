# Derived PS-ARC hybrid interfaces on fresh next128 20MiB

Study `sc_psarc_hybrid_next128_v1` (2027-01-01). **Derived architecture, NOT
Original ARC.** Keeps the PS-ARC recurrence structure from
`research/sc_psarc_next128_v1/`: fixed official phi, fixed pre-state input
injection, dense role-separated ingestion `W_in` and cycled autonomous
`W_auto[0..K-1]`, orthogonal QR init, fresh next128 20MiB split, same
train/val/test windows and batch4096 full-epoch (5120 updates) schedule.
Only the learned-interface ablations below change:

- learned 16-way linear output head (`H`, optional bias) instead of the fixed
  15-bit simplex15 decoder (prep + 15 readouts -> prep + 1 head);
- learned 16xN token embedding `E` (initialized to the fixed 4-bit stream
  scaled by beta7) instead of fixed 4-bit injection, with tied or untied output;
- validation screens over prep steps, learning rate, injection scale beta, and
  400/1000-update budgets.

Parameter/MAC accounting (N width, K cycle, P prep):
- fixed decoder: params `(1+K)N^2`, MAC `(8+P+15)N^2 + 32N`;
- learned head with fixed 4-bit input: params `(1+K)N^2 + 16N + 16`,
  MAC `(8+P)N^2 + 16N`;
- learned embedding+head tied: params `(1+K)N^2 + 16N`,
  MAC `(8+P)N^2 + 16N`;
- learned embedding+head untied: params `(1+K)N^2 + 32N + 16`,
  MAC `(8+P)N^2 + 16N`.

All screens are single-seed (seed0), validation-selection oriented; 400-update
results are 8% epoch probes, not final performance claims. Indicators: learned
head/embedding models are marked `head`/`emb`; `tiedb` additionally divides the
tied logits by beta7 as a head-scale repair. All calibration tau=1.0 except one
negative tiedb-p0 run selected tau0.75; details in the verifier.

## Screen 1: interfaces at prep4 vs fixed PS-ARC (`psarc_hybrid_next128_scr1`)
400 updates, lr1e-3, beta7, width387 (385 for embedding variants matched params).

| variant | params | MAC/pred | val token/BPC | test token/BPC |
|---|---:|---:|---:|---:|
| fixed 15-bit PS-ARC K6 w387 p4 | 1,048,383 | 4,056,147 | **0.652710 / 1.534893** | **0.661743 / 1.504734** |
| learned head p4 | 1,054,591 | 1,803,420 | 0.640991 / 1.590904 | 0.652832 / 1.555514 |
| learned emb+head untied p4 | 1,049,911 | 1,784,860 | 0.644287 / 1.590561 | 0.650879 / 1.557367 |
| learned emb+head tied p4 | 1,043,735 | 1,784,860 | 0.629639 / 1.692555 | 0.639771 / 1.661794 |
| learned emb+head tied/beta p4 | 1,043,735 | 1,784,860 | 0.621338 / 1.792833 | 0.634033 / 1.758980 |
| learned head p0 | 1,054,591 | 1,204,344 | 0.583740 / 1.907669 | 0.598022 / 1.868721 |
| tied/beta emb+head p0 | 1,043,735 | 1,191,960 | 0.511597 / 2.472044 | 0.521362 / 2.445663 |
| tied/beta emb+head p8 | 1,043,735 | 2,377,760 | 0.634766 / 1.754037 | 0.643311 / 1.722964 |

At prep4 the fixed 15-bit decoder still beats all learned interfaces on
validation token/BPC; learned head is closer than learned embedding. Removing
prep (p0) is catastrophic; prep8 recovers only partially.

## Screen 2: prep sweep p8/12/16 (`psarc_hybrid_next128_scr2`)
400 updates, lr1e-3, beta7.

| variant | prep | params | MAC/pred | val token/BPC | test token/BPC |
|---|---:|---:|---:|---:|---:|
| learned head | 8 | 1,054,591 | 2,402,496 | 0.647827 / 1.546267 | 0.659546 / 1.512150 |
| learned head | 12 | 1,054,591 | 3,001,572 | 0.652710 / 1.524722 | 0.663818 / 1.492856 |
| learned head | 16 | 1,054,591 | 3,600,648 | 0.654663 / 1.507159 | 0.665039 / 1.486196 |
| untied emb+head | 8 | 1,049,911 | 2,377,760 | 0.644775 / 1.544361 | 0.660767 / 1.522784 |
| untied emb+head | 12 | 1,049,911 | 2,970,660 | 0.653809 / 1.514398 | 0.663086 / 1.490878 |
| untied emb+head | 16 | 1,049,911 | 3,563,560 | 0.651855 / 1.515120 | 0.663574 / 1.485961 |

More prep steps improve both learned-head val metrics; learned embedding does
not beat fixed 4-bit input at matched prep (untied emb p16 val0.651855/1.515120
vs fixed-input head p16 val0.654663/1.507159), so fixed input is retained. In
this 400-update probe the p16 learned head also edges screen1's fixed-decoder
p4 model on both val and test metrics while using slightly fewer MAC
(3,600,648 vs4,056,147) and slightly more params (1,054,591 vs1,048,383);
screen1 fixed and screen2 p16 are separate short runs, so full-epoch
confirmation is required.

## Screen 3: prep sweep p18/19/20/24/32 (`psarc_hybrid_next128_scr3`)
400 updates, lr1e-3, beta7, learned head fixed 4-bit input.

| prep | MAC/pred | val token/BPC | test token/BPC |
|---:|---:|---:|---:|
| 18 | 3,900,186 | 0.651367 / 1.512042 | 0.669922 / 1.476095 |
| **19** | 4,049,955 | **0.653564 / 1.502424** | 0.664917 / 1.478561 |
| 20 | 4,199,724 | 0.651611 / 1.510856 | 0.666016 / 1.482431 |
| 24 | 4,798,800 | 0.651367 / 1.511035 | 0.667358 / 1.477023 |
| 32 | 5,996,952 | 0.650024 / 1.521140 | 0.662109 / 1.485980 |

p19 has lowest validation BPC; p16 vs p19 is mixed (p16 higher val token,
p19 lower val BPC), so both were kept for the lr screen.

## Screen 4: lr and beta screens around p16 (`scr_lr_*`, `scr_p16_*`)
400 updates, orth, learned head fixed 4-bit input.

- lr screen on p16: lr1.5e-3 selected best val token `0.655884` / BPC `1.502394`
  (test `0.666382 / 1.472799`), beating lr1e-3 `0.654663/1.507159`, lr1.25e-3
  `1.505717`, lr1.75e-3 `1.506789`, lr2e-3 `1.514442`, lr6e-4 `1.551736`.
  On p19 lr1.5e-3 gave `0.653442/1.515303`, worse val BPC than lr1e-3 p19.
- beta screen p16 lr1.5e-3: beta4 highest val token `0.657593` (BPC1.499300),
  beta5 lowest val BPC `1.493049`, beta6 `1.501803`, beta7 `1.502394`, beta8
  `1.504610`, beta10 `1.519583` (nonmonotonic).
- 1000-update beta recheck p16 lr1.5e-3: beta7 now best validation token
  `0.683105` / BPC `1.372798`, beating beta4 `0.678833/1.375898`, beta5
  `0.682617/1.380598`, beta6 `0.682495/1.376864`; beta7 retained.
- Selected learned-head screen config for full-epoch test: K6 w387 prep16
  beta7 orth lr1.5e-3->1.5e-4, fixed 4-bit input, learned 16-way head.
  Full-epoch runs, EMA, checkpoint and wall result are appended after completion.

## Full-epoch result (seeds0,1): K6 w387 prep16 learned head, EMA
(`psarc_hybrid_next128_full_p16_b7_lr15`, `verify_psarc_hybrid_full.py`)

Protocol: full epoch 5120x4096=20,971,520 windows, batch4096, orth init,
beta7 fixed 4-bit injection, learned untied 16-way head, AdamW wd0.01,
cosine lr1.5e-3->1.5e-4, clip1.0, EMA `.99/.995/.999` evaluated in-process.
Accounting: params1,054,591 (`(1+6)*387^2 + 16*387 + 16`), MAC3,600,648
(`(8+16)*387^2 + 16*387` = 0.181x packed ARC1024). Both raw and EMA states
select tau=1.0 with zero calibration BPC change.

| seed | raw val token/BPC | raw test token/BPC | EMA .995 val token/BPC | EMA .995 test token/BPC | wall s |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.707153 / 1.248805 | 0.716431 / 1.238394 | 0.707886 / 1.239160 | 0.718384 / 1.227334 | 350.0 |
| 1 | 0.705566 / 1.248899 | 0.715820 / 1.236666 | 0.707275 / 1.240037 | 0.718994 / 1.225321 | 336.7 |

EMA decay validation selection (mean val BPC):
`.995 1.239599 < .99 1.239715 < raw 1.248852 < .999 1.251222`.
`.995` mean test token `0.718689`, BPC `1.226328`; `.99` gives
`0.718750 / 1.226814` (higher test token, worse BPC), `.999` degrades to
`0.715088 / 1.237946`. Summary mean wall343.4s.

Comparisons (seeds0,1 paired, same fresh next128 split):
- **Matched TF1024** (`0.716370/1.226177`, params1,048,112, MAC19,965,504):
  hybrid EMA.995 wins test token on both seeds (+0.00171, +0.00293; mean
  +0.00232) and validation both metrics (val token0.707581 vs0.702271, BPC
  1.239599 vs1.249248), but loses mean test BPC by +0.000151 (seed0 worse
  +0.00139, seed1 better -0.00109). Mixed, not a clean win.
- **Fixed-decoder PS-ARC K6 w387 beta7 EMA.995** (same seeds0,1 mean
  `0.717957/1.223664`, val`0.706055/1.239497`): hybrid trades BPC for token:
  test token higher (+0.00073), val token higher (+0.00153), test BPC worse
  (+0.00266), val BPC slightly worse (+0.00010); MAC lower (0.181x vs0.204x
  packed), params slightly higher (+6,208), recorded wall faster (343.4s vs
  386.7s).
- Context8-majority test token `0.725830` remains above hybrid mean.

### Seeds2,3 replication and combined n=4
(`full_p16_b7_lr15_s23`, `verify_psarc_hybrid_full_s23.py` 8/8)

Seeds2,3 used the identical protocol; checkpoints including EMA states were
saved for these seeds. Validation on seeds2,3 again selects `.995` by lowest
mean val BPC (`.995 1.236060 < .99 1.236813 < raw 1.246957 < .999 1.248628`)
and all tau=1.0 with no calibration BPC change.

| seed | raw test token/BPC | EMA .995 val token/BPC | EMA .995 test token/BPC | wall s |
|---:|---:|---:|---:|---:|
| 2 | 0.716187 / 1.236656 | 0.707886 / 1.233142 | 0.718384 / 1.225064 | 355.7 |
| 3 | 0.716797 / 1.236424 | 0.707886 / 1.238978 | 0.718506 / 1.227932 | 336.4 |

Seeds2,3 mean test token/BPC `0.718445/1.226498`, val `0.707886/1.236060`.
Combined n=4 EMA .995 mean: **test token `0.718567 ± 0.000291`, test BPC
`1.226413 ± 0.001434`**, val token/BPC `0.707733 ± 0.000305 /
1.237829 ± 0.003159`, mean wall `344.7s`. Across all 4 seeds, `.995` has the
lowest val BPC and best test token/BPC mean among raw/.99/.995/.999; only `.99`
slightly edges val token (`0.708038` vs `0.707733`) while losing test metrics.

Comparisons, combined n=4:
- **Matched TF1024 (2 seeds, `0.716370/1.226177`)**: hybrid token wins all
  4/4 seeds against the TF mean (mean +0.002197) and validation wins both
  metrics on all 4/4 seeds; test BPC loses the mean narrowly by +0.000236,
  with split 2/4 vs TF mean (seeds0/3 lose, seeds1/2 win). Against the paired
  TF seeds0/1 it is 1/2 on BPC and 2/2 on token. Still mixed overall, now with
  clear token/validation advantage and near-parity test BPC.
- **Fixed-decoder PS-ARC K6 w387 beta7 EMA.995 (4 seeds,
  `0.717346/1.224987`)**: hybrid wins test token (+0.001221), val token
  (+0.001251) and val BPC (-0.003946), loses test BPC (+0.001426). Hybrid has
  lower MAC (0.181x vs0.204x packed), slightly more params (+6,208), and faster
  recorded wall (344.7s vs380.9s). Mixed but broader token/validation win.
- Context8-majority test token `0.725830` remains above hybrid mean by
  +0.007263.

## 1000-update K/prep screens (`scr6_1000`)

Single-seed 1000-update validation screens (`verify_psarc_hybrid_scr6.py`
5/5; lr1.5e-3->1.5e-4, beta7, orth, batch4096, no EMA) tested wider K and
higher prep around the full-epoch-selected interface. All tau=1.0 with no
calibration BPC change.

| variant | K | width | prep | params | MAC | val token/BPC | test token/BPC |
|---|---:|---:|---:|---:|---:|---:|---:|
| k5_w417_p16 | 5 | 417 | 16 | 1,050,022 | 4,180,008 | 0.681885 / 1.370029 | 0.690674 / 1.357609 |
| k6_w387_p16 | 6 | 387 | 16 | 1,054,591 | 3,600,648 | 0.683105 / 1.372798 | 0.691284 / 1.356022 |
| k7_w361_p16 | 7 | 361 | 16 | 1,048,360 | 3,133,480 | 0.680542 / 1.376757 | 0.689941 / 1.368058 |
| k10_w308_p16 | 10 | 308 | 16 | 1,048,448 | 2,281,664 | 0.674316 / 1.402575 | 0.688232 / 1.381447 |
| k6_w387_p17 | 6 | 387 | 17 | 1,054,591 | 3,750,417 | 0.677856 / 1.384217 | 0.688721 / 1.353875 |
| k6_w387_p18 | 6 | 387 | 18 | 1,054,591 | 3,900,186 | 0.676758 / 1.388487 | 0.686523 / 1.367245 |
| k6_w387_p19 | 6 | 387 | 19 | 1,054,591 | 4,049,955 | 0.678589 / 1.389045 | 0.690796 / 1.369552 |
| k6_w387_p20 | 6 | 387 | 20 | 1,054,591 | 4,199,724 | 0.676758 / 1.388967 | 0.687500 / 1.367993 |

- K sweep: K5 has the lowest validation BPC (1.370029), while K6 has higher
  validation token (0.683105) and better test token/BPC; K7 and K10 are worse
  on validation BPC. K5/K6 are a validation split, so no clear K win; K6 is
  retained from the full-epoch selection.
- Prep sweep 16-20: prep16 has the best validation token and BPC; prep17 has a
  slightly better test BPC (1.353875 vs 1.356022) but lower validation token
  and worse validation BPC; prep18-20 are worse. Prep16 is retained; no
  evidence to raise prep.
- These are short single-seed screens, not full-epoch confirmations.

## Error diagnosis on EMA.995 checkpoints (seeds2,3)

`research/sc_psarc_next128_v1/diagnose_psarc_next128.py` evaluated saved EMA
`.995` checkpoints on test_eval and decomposed errors against the train
context8-majority lookup (`diagnose_hybrid_p16_ema995_s{2,3}_test.json`):
- Seen contexts (8013/8192 =97.81%): hybrid token `0.7217` vs majority
  `0.7385`; majority-right-model-wrong 370/373 cases vs model-right-majority-
  wrong 235/238. On very frequent contexts (support>=11, 7320 windows) hybrid
  `0.7301` vs majority `0.7423`; on support4-10 hybrid `0.6627` vs0.7249.
- Unseen contexts (179, 2.19%): hybrid dramatically beats majority default
  (`0.570/0.575` token vs `0.156`, BPC2.05/2.01), gaining 80/80
  model-right-majority-wrong cases vs 6/5 losses.
- Model agrees with majority on 87.46%/87.43% of windows; when agreeing it is
  `0.7774/0.7774` accurate, when disagreeing only `0.3067/0.3087`.
The dominant gap is failure to match frequent-context majority memorization
while already exploiting unseen contexts. This points to an explicit memory/
retrieval interface (Track C attention/memory) or stronger context-memorization
capacity as the next hypothesis, not more of the same scalar recurrence alone.

## Derived explicit context8 memory decoder (NOT Original ARC)

`eval_context_memory_decoder.py` tests the explicit-memory hypothesis directly.
It builds an exact empirical context8 target histogram from the train split
(`990,672` unique contexts, `15,850,752` int32 counts, 71,328,384 bytes
estimated keys+counts) and blends its smoothed predictive distribution with a
saved hybrid checkpoint:
```
p_emp = (count[c] + m * p_unigram) / (support[c] + m)
w     = alpha * support[c] / (support[c] + k)
p     = (1 - w) * p_model + w * p_emp
```
This is a **derived memory-augmented decoder**, not Original ARC and not a
dense-parameter-matched model: the nonparametric memory table is ~71.3MB
(~17x the 4.2MB FP32 dense weights of the 1,054,591-parameter hybrid; its
15.85M int32 count entries are outside dense params/MAC), built once in ~41s
with no gradients, and queried by sorted-key binary search. Hyperparameters
over a 343-point grid (`alpha`, `k`, `m`) are selected on validation BPC only;
test is reported once for the selected setting. Small fixes to the grid script
(finer `m`, added fixed-prior transfer row, nextnext dataset option) were made
before these final receipts; the receipt verifier checks grid/selection logic
and exact saved values.

Results on next128 (3 saved checkpoints; validation selects
`alpha=0.9, k=4, m=0.25` for all three):

| checkpoint | raw test token/BPC | selected test token/BPC | selected val token/BPC |
|---|---:|---:|---:|
| s0 raw | 0.716431 / 1.238394 | **0.735596 / 1.125343** | 0.727051 / 1.132159 |
| s2 EMA.995 | 0.718384 / 1.225064 | **0.736084 / 1.123234** | 0.727539 / 1.129172 |
| s3 EMA.995 | 0.718506 / 1.227932 | **0.735596 / 1.124314** | 0.728271 / 1.130554 |

Mean selected test token/BPC `0.735758/1.124297` (raw model mean
`0.717774/1.230463`), validation mean `0.727620/1.130628`. The fixed prior
transfer setting `(0.9,4,1)` gives very similar test means
`0.735189/1.130507`, so the gain is not dependent on fine validation tuning.
The empirical-only smoothed count model (`m=1`) already reaches test token
`0.7265625`/BPC `1.207885`, slightly above the context8-majority token
`0.725830`, while the model+memory blend far exceeds both. This directly closes
the memorization gap diagnosed above; the blend's support weight naturally
falls back to the neural model for unseen/low-support contexts.

Cross-slice check on nextnext128 (hybrid still frozen from next128, memory
counts adapted from the nextnext train split: `1,066,942` contexts,
`17,071,072` counts, 76,819,824 bytes, ~50.6s build; validation selects
`alpha=0.9,k=2,m=0.25` for all three):

- Raw hybrid transfer: test `0.701782/1.251476` (s0 raw),
  `0.703857/1.237156` (s2), `0.704468/1.240338` (s3), mean
  `0.703369/1.242990`. Against nextnext-trained baselines this is mixed: token
  wins 2/3 vs matched TF1024 mean `0.702393` (BPC loses all 3 vs `1.229439`);
  BPC beats nextnext ARC1024 EMA.995 `1.262543` all 3 while token loses all 3;
  vs strong TF `0.702759/1.248057` splits (s2/s3 both better, s0 both worse).
- With slice-adapted memory: selected test `0.729858/1.123651` (s0),
  `0.728638/1.120465` (s2), `0.727783/1.122996` (s3), mean
  `0.728760/1.122371`, val token/BPC mean `0.7330/1.1325`; all well above the
  nextnext context8-majority token `0.720337`. This confirms the memory gain
  is not an artifact of one slice or of test leakage; memory counts come only
  from each slice's train split.

### Memory storage budget sweep

`memory_budget_sweep.py` caps the retained train contexts to the top-M by
support (same 343-point validation-only grid per budget; test reported once).
On next128 (3 checkpoints; selected test mean token/BPC, test hit fraction):

| retained contexts | storage MiB | test hit frac | test token | test BPC |
|---:|---:|---:|---:|---:|
| 1,024 | 0.07 | 0.2195 | 0.717529 | 1.225805 |
| 4,096 | 0.28 | 0.3805 | 0.716838 | 1.220369 |
| 16,384 | 1.12 | 0.5790 | 0.717896 | 1.203848 |
| 65,536 | 4.50 | 0.7828 | 0.724365 | 1.170743 |
| 262,144 | 18.00 | 0.9178 | 0.732463 | 1.137814 |
| 524,288 | 36.00 | 0.9600 | 0.735311 | 1.125871 |
| 990,672 (full) | 68.02 | 0.9781 | 0.735758 | 1.124297 |

The curve is monotone in storage and BPC. At 65,536 contexts (4.5MiB,
comparable to the 4.2MiB dense FP32 model weights) test BPC already improves
by >0.05 over the raw model, while two-thirds of the discounting/hit coverage
comes from the top 262k-524k contexts. The remaining rare contexts contribute
only ~0.0016 BPC on average (max ~0.0020 across seeds). Nextnext128 shows the
same monotone curve (test BPC mean `1.240266 -> 1.233082 -> 1.213098 ->
1.174814 -> 1.133727 -> 1.125906 -> 1.122371`), so the storage-performance
tradeoff is stable across slices. Even 1MiB/modest tables improve over the raw
hybrid, but full gains require tens of MiB of nonparametric storage outside
dense params/MAC.

## Inference speed and backend overhead

`weights/hyb_next128_psarc_head_k6_w387_p16_s{0,1}.pt` are raw model
checkpoints saved at the end of the full run (not committed; generated
locally). `speed_bench_hybrid.py` measured as-implemented inference (custom
autograd `_PhiFn`) and `speed_bench_hybrid_fast.py` re-expressed forward-only
phi without custom autograd or derivative computation, verified output
bitwise identical (`max_abs_out_diff=0.0`, decode checksums equal).

| seed | batch | as-implemented ms | plain-phi eval ms | same-process speedup |
|---:|---:|---:|---:|---:|
| 0 | 1 | 27.39 | 19.31 | 1.42x |
| 0 | 512 | 36.99 | 26.16 | 1.41x |
| 1 | 1 | 27.02 | 20.83 | 1.30x |
| 1 | 512 | 46.06 | 25.08 | 1.84x |

Absolute latency drifted across sessions on the same reported RTX3080 Laptop
GPU (an earlier as-implemented pass gave 31-35ms/39-40ms, and a same-session
random-weight packed-ARC-19-step reference gave 36-41ms), so absolute numbers
from different sessions are not comparable; only same-process comparisons are
used as evidence. Plain-phi is an exact inference-only backend change, not a
model change; `torch.compile`/CUDA-graph work is future.

`speed_compare_same_session.py` puts hybrid (trained raw checkpoint s0) and the
exact packed-ARC1024-H19 and matched/strong TF1024-H19 baseline graphs in one
process back-to-back (baseline weights deterministic random because their
saved next128 checkpoints are absent locally; latency depends on graph shapes,
not weight values). Same-session medians (ms, batch1 / batch512):

| graph | B1 ms | B512 ms |
|---|---:|---:|
| hybrid as-implemented (custom `_PhiFn`) | 50.93 | 50.68 |
| hybrid plain-phi eval (exact) | 35.37 | 37.58 |
| packed ARC1024 H19 graph | 41.60 | 40.19 |
| matched TF1024 H19 graph | 4.25 | 11.36 |
| strong TF1024 H19 graph | 4.08 | 10.67 |

Plain-phi hybrid is 0.850x/0.935x packed-ARC graph latency (only 6-15% faster
despite 0.181x vs0.204x MAC; launch-bound), but still 8.33x/3.31x slower than
matched TF at batch1/512. This confirms sequential-loop launch/CPU overhead is
the inference bottleneck; no inference speed win over TF.

## Verification

`verify_psarc_hybrid_screens.py` (moved here from sc_psarc_next128_v1) checks
the frozen core hash, all 17 screen tags / 36 runs protocol/accounting/finite
values, each screen's selection logic and negative results, and temperature
calibration behavior (35/36 tau=1.0 with no BPC change; only negative
tiedb-p0 selects tau0.75 and remains far worse).
`verify_psarc_hybrid_full.py` verifies the seeds0,1 full-epoch learned-head
protocol/accounting, exact raw and EMA means, validation-selected `.995`,
matched-TF/PS-ARC comparisons (including mixed BPC/token tradeoff), and
temperature behavior. `verify_psarc_hybrid_full_s23.py` verifies seeds2,3 and
combined n=4 means/selection, TF and PS-ARC comparisons, saved diagnosis
reports matching CSV metrics and decomposition sums.
`verify_psarc_hybrid_speed.py` (4/4) checks the plain-phi bitwise-equivalence
and same-process speedup receipts and the same-session graph comparison ratios.
`verify_psarc_hybrid_scr6.py` (5/5) verifies the 1000-update K/prep screens
(protocol/accounting, exact means, K5/K6 validation split, prep16 retention).
`verify_psarc_hybrid_memory.py` (7/7) verifies all 6 memory-decoder receipts:
complete 343-point grid, validation-only selection exact, raw model matching
next128 CSV, memory table accounting, exact next128 selected/fixed metrics, and
nextnext cross-slice raw/selected/fixed metrics.
`verify_psarc_hybrid_memory_budget.py` (5/5) verifies both budget-sweep JSONs:
7 caps x 3 checkpoints, 72B/context storage accounting, monotonic hit rates,
validation-BPC selection never worse than fixed prior, full-budget rows exactly
reproducing the standalone receipts, and exact 3-checkpoint mean curves.

## Limits

Derived architecture, not Original ARC; single-seed short validation screens
plus 4-seed full-epoch confirmation (seeds0-3) for the learned-head p16 config;
fresh next128 20MiB slice only; no frontier LM available; inference latency is
session-sensitive and training wall speed is recorded separately from
synthetic same-session baseline graphs; no frontier-superiority claim is made.
