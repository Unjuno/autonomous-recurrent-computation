# Architecture analysis meeting brief (2027-01-01)

Status: evidence synthesis for discussion, not a new experimental claim.
Original ARC (`arc/core.py`) remains frozen; all proposed extensions below are
explicitly derived variants unless marked Original ARC.

## 1. Bottom line

Current Original ARC reaches token accuracy near matched GPT on fresh
TinyStories slices but loses BPC, long-context robustness, and GPU speed; no
frontier-scale baseline comparison is available locally. The strongest positive
derived signal found so far is **PS-ARC: role/phase-separated dense transitions**
(input-ingestion `W_in`; K cycled autonomous-compute matrices `W_auto[k]`; fixed
pre-state input map `B` with fixed validated injection scale beta; orthogonal
init), not gates, symmetric W, pruning, low-rank W, or readout/bias changes.
Validation-only search found K=6, width387, beta7. Full-epoch seeds0/1 at
matched effective params (1,048,383) reaches raw test `0.715820±0.000863 /
1.235219±0.000080` at **0.204x packed MAC** and wall406s vs724s. Validation-
selected EMA .995 improves this to **0.717957±0.001813 / 1.223664±0.000478**
(per-seed `0.716675/1.223326`, `0.719238/1.224002`): this beats matched TF1024
(`0.716370±0.000432 / 1.226177±0.000333`) on both test means (token seed0 tie,
seed1 win; BPC both seeds win), beats packed ARC1024 and strong TF on both
metrics both seeds, and uses 0.204x analytic MAC; wall386.7s vs matched TF367s
(1.054x). Context8-majority token0.725830 remains above. Derived PS-ARC, 2
seeds/fresh20MiB slice; no frontier claim.

## 2. Evidence summary

- Original ARC TinyStories (fixed 16-symbol interface, same data):
  - fresh next128 20MiB full epoch, seeds0/1: ARC1024 EMA.995 mean
    `0.713623/1.266783` vs matched TF `0.716370/1.226177` (TF wins both on2/2);
    strong TF lr2 BPC `1.255792` wins2/2; context8-majority token `0.725830`.
  - fresh nextnext 24MiB full epoch seed0: ARC EMA.995 `0.705322/1.262543`
    beats matched TF token `0.702393` (+0.29pt) and strong TF `0.702759`
    (+0.26pt), but loses BPC to both (`1.229439`/`1.248057`); context8-majority
    `0.720337` remains above; GPU TF batch1 8.23-8.58x, batch512 1.21-1.27x faster.
- Ablation evidence (synthetic controlled tasks, 5 paired seeds unless noted):
  - Activation: phi and clipped central-quadratic pass5/5; tanh/ReLU fail0/5.
  - Symmetry fails0/5 and loses transient gain `1.00` vs `1.94` (non-normality
    is functionally material).
  - Explicit per-unit gate fails (NMSE `0.20`, 0/5); learned bias/constant
    coordinate/readout changes pass but do not improve paired wins.
  - Unstructured pruning fails0/5 even at25% removed; block masks preserve
    function partially but are slower than dense at width64.
  - Low-rank constraints give no robust improvement; rank8/16 lose0/5 paired
    wins; orthogonality regularization neutral.
  - Precision: FP32/FP64/BF16 training stable, FP16 autocast unstable0/5;
    inference FP16 weights/state/accumulator near-lossless, INT8 degrades~4-7x.
- Sequential-context evidence:
  - packed one-shot beats naive sequential single-W on shared task5/5; full
    BPTT beats TBPTT2/4/8 (5/5); reset-tokens and terminal-only loss fail0/5.
  - pre-state injection `phi((h+Bx)W^T)` beats preactivation injection5/5;
    carry/replay exact equality max diff0.
  - branch vs commit state drift ratio1.63-2.25 and future-input state
    difference1.46-1.83 for T>=1 -> autonomous steps must not be silently
    committed without evaluation.
  - memory length: distractor recall passes at trained L5/L11 but collapses0/5
    at L33/64/256/1024 (NMSE1.59-6.14; raw MSE~3e-5 ->0.328 at L64).
  - **phase-separated W** positive at small/mid widths:
    - enwik8 bytes 2k updates, 5 seeds: w90 `params16200`, `MAC0.516x` packed,
      test BPB `4.9424` / token `0.1900` beats packed `5.1183/0.1692` and
      seq-single `5.1097/0.1690` 5/5 both; beats unigram BPB `5.1343`/token
      `0.1373`, below context8-majority `0.2452`.
    - fresh nextnext24MiB full epoch, widths90/128, seeds0/1: sep_w90
      `0.6144/1.7372` beats packed_w128 `0.6090/1.7783` 2/2 both with fewer
      params and MAC0.712x; seq-single is worse `0.5908/1.8495`.
    - scaling failure at normal-init lr1e-3: w724 seed0 `0.4341/2.6622`,
      seed1 `0.7107/1.2815`; w1024 both `~0.3248/3.1473`.
  - **orthogonal-init + width-appropriate lr resolves w724 collapse (new)**:
    validation sweep (400 updates, seed0) selected orth+lr1e-3 (val
    `0.6293/1.6517` vs normal lr6 `0.6144/1.7446`). Full epoch seeds0/1:
    orth w724 **test token `0.716492±0.001122`, BPC `1.258395±0.004303`**,
    params1,048,352, MAC0.712x packed, wall638s vs packed724s. This beats
    packed ARC1024 EMA.995 (`0.713623/1.266783`) on BOTH metrics on BOTH seeds;
    token edges matched TF mean (`0.716370`) and beats strong TF (`0.711060`)
    on both seeds; BPC still loses matched TF `1.226177` (+0.0322) and narrowly
    strong TF `1.255792` (+0.0026) on both seeds; context8-majority `0.725830`
    remains above.
  - **w1024 orth + width-lr sweep completes scaling check (new)**: validation
    selected orth+lr6e-4 (`val0.6399/1.6195` vs normal lr6 `0.5850/1.9158`).
    Full-epoch seeds0/1: **test token `0.716064±0.000173`, BPC
    `1.235338±0.002774`** (seed0 `0.715942/1.233376`, seed1
    `0.716187/1.237299`), params2,097,152 (2x packed), MAC28,344,320 (1.423x),
    wall1019s. Fixes prior normal w1024 collapse (`0.3248/3.1473`). Beats packed
    ARC1024 EMA.995 and strong TF on both metrics both seeds; vs matched TF
    loses token mean narrowly (`0.716064` vs `0.716370`, 1/2 seed split) and BPC
    both seeds (+0.00916), below context8-majority `0.725830`, wall2.78x TF.
    Width scaling shrinks BPC gap (+0.0322 at w724 -> +0.0092 at w1024) but does
    not close it; matched-param efficiency still has larger BPC gap and speed
    remains far behind GPT.
  - **PS-ARC periodic K + injection scale (new main result, 2027-01-01)**:
    validation-only screens on fresh next128 20MiB (400 updates, seed0) selected
    K=6/w387/beta7/orth/lr1e-3 (7 dense matrices total, fixed pre-state injection
    scaled beta7, same fixed phi/B/readout). Full epoch seeds0/1:
    **test token `0.715820±0.000863`, BPC `1.235219±0.000080`, val
    `0.705017/1.248870`, params1,048,383, MAC4,056,147=0.204x packed,
    wall406.4s**. Per-seed `0.715210/1.235276` and `0.716431/1.235162`.
    Beats packed ARC1024 EMA.995 both metrics both seeds and strong TF both
    metrics both seeds; vs matched TF token mean -0.00055 (1/2 seed split), test
    BPC +0.00904 both seeds, but validation beats TF both metrics. Context8
    majority token0.725830 still above; wall1.108x matched TF despite5x lower
    MAC. Screens also showed orthogonal init fixes collapse, larger beta lowers
    val BPC to a nonmonotonic optimum (K3 beta8, K6 beta7), and temperature
    calibration tau=1.0 never helps. These are derived PS-ARC, not Original ARC,
    and only2 seeds/fresh20MiB slice.
  - **PS-ARC EMA update (2027-01-01)**: adding EMA on the same raw training run
    (raw bitwise identical), validation selects .995 over .99/.999:
    **test token `0.717957±0.001813`, BPC `1.223664±0.000478`, val
    `0.706055/1.239497`, wall386.7s**. This now beats matched TF1024 on both
    test means (token +0.001586: seed0 tie, seed1 win; BPC -0.002513: both seeds
    win) at matched params/0.204x MAC, beats packed ARC/strong TF both metrics
    both seeds, but wall remains1.054x matched TF and context8-majority token
    `0.725830` remains above. EMA .99 gives test `0.717590/1.224528`, .999 is
    mixed/worse `0.715698/1.232781`; decay must be validation-selected.
  - **PS-ARC 4-seed replication (2027-01-01)**: adding seeds2,3 with the
    identical full-epoch protocol, validation again selects `.995`. Combined
    n=4 EMA.995 test **`0.717346±0.001339` token / `1.224987±0.005365` BPC**,
    val `0.706482/1.241775`, wall `380.9s` (`verify_psarc_..._ema_s23.py`5/5).
    Mean beats matched TF1024 both test means and validation both metrics, but
    paired evidence is mixed: BPC wins3/4 seeds (seed2 loses), token wins2/4 plus
    seed0 exact tie and seed2 loss; matched TF has only2 seeds, so seeds2/3 use
    its 2-seed mean. Context8-majority0.725830 still above; wall1.039x matched
    TF despite0.204x MAC; derived, fresh20MiB only, no frontier claim.

## 3. Proposed architecture tracks

### Track A — frozen Original ARC reference
Do not modify `arc/core.py`; continue scale/data/EMA/lr baseline accounting.
Use as the honesty anchor and negative-result reference.

### Track B — PS-ARC (Phase-Separated ARC, primary derived candidate)
Fixed phi, fixed pre-state input map `B` scaled by validated beta, fixed readout
codebook; dense role-separated weights:
```
ingestion:   h_t = phi((h_{t-1} + beta B x_t) W_in^T)
autonomous:  h_t = phi(h_{t-1} W_auto[t % K]^T)
```
Validated config: K=6, width387 (matched effective params vs ARC1024), beta7
(validation-selected), orthogonal init, lr1e-3 cosine, full BPTT, pre-state
injection, intermediate readout times. No explicit gates/attention. K=2/3/6
screens improved matched-param validation BPC over K1; beta sweep nonmonotonic
with optimum beta8 for K3 and beta7 for K6.

Immediate requirements before claiming a win:
1. width-dependent lr/warmup/stability sweep at w724/w1024 (normal vs orthogonal
   init; lower lr than1e-3), validation-only selection — **w724 done (orth+lr1e-3
   selected, full seeds0/1 beats packed ARC both metrics both seeds, MAC0.712x,
   wall0.882x, still BPC loss vs matched TF and below context-majority)**;
   w1024 done (orth+lr6e-4 full seeds0/1 near matched TF BPC at 2x params,
   still BPC loss +0.0092 and wall2.78x); PS-ARC K6 w387 beta7 done (matched
   params, 0.204x MAC, beats packed ARC/strong TF both metrics both seeds,
   test BPC loss vs matched TF +0.00904, val beats matched TF both metrics);
2. full-epoch paired-seed comparison at matched params/MAC vs packed ARC and
   matched/strong GPT — PS-ARC K6+EMA.995 now passes vs packed ARC/strong TF
   and beats matched TF on both test means (token tie+win, BPC both win) at
   matched params/0.204x MAC; 4-seed replication done (mean still beats matched
   TF both metrics but per-seed mixed, BPC3/4, token2/4+1 tie); need more seeds
   / same-seed TF replication, error analysis, and context-majority gap closure;
3. wall-time/latency benchmark: K6 w387+EMA wall386.7s vs matched TF367s
   despite 0.204x MAC; Python sequential loop/launch overhead still erodes speed;
4. fix long-context collapse (state drift/phase schedule) before memory claims;
   test larger-data/slice scaling and K8/K10 or hybrid interface after K6.

### Track C — frontier-chasing derived hybrid (clearly not Original ARC)
If fixed-code I/O remains the ceiling, add learned embedding/small output head
and/or thin causal attention on top of PS-ARC recurrence for exact local
retrieval, with matched-parameter/MAC GPT baselines. Existing repository derived
step-LM and hybrid-attention evidence motivates this, but it is a separate
architecture family and must never be reported as Original ARC.

## 4. Kill list / deprioritize
Symmetric W, explicit gates, unstructured pruning, low-rank forcing, bias/readout
tweaks, and naive sequential single-W are not primary axes on current evidence.
Treat FP16 training instability and long-context collapse as known failure modes
to handle explicitly.

## 5. Decision requested at meeting
Approve Track B PS-ARC width-stability milestone first (w724 matched-param,
w1024 scaling, multi-seed full epoch), keep Track A frozen, and only start
Track C frontier hybrid after Track B stability gate passes. No frontier/
equal-quality/speed claim is supported yet.
