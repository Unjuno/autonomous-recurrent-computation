# Architecture analysis meeting brief (2027-01-01)

Status: evidence synthesis for discussion, not a new experimental claim.
Original ARC (`arc/core.py`) remains frozen; all proposed extensions below are
explicitly derived variants unless marked Original ARC.

## 1. Bottom line

Current Original ARC reaches token accuracy near matched GPT on fresh
TinyStories slices but loses BPC, long-context robustness, and GPU speed; no
frontier-scale baseline comparison is available locally. The strongest positive
derived signal found so far is **role/phase-separated dense transitions**
(input-ingestion `W_in` vs autonomous-compute `W_auto`, with a fixed pre-state
input map `B`), not gates, symmetric W, pruning, low-rank W, or readout/bias
changes. Its small/mid-width gains are real but **do not survive naive scaling
to width724/1024 at fixed lr1e-3**, so the next engineering gate is
width-dependent optimization/stability before any architecture claim.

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
    remains above. w1024 orth stable/full test still pending.

## 3. Proposed architecture tracks

### Track A — frozen Original ARC reference
Do not modify `arc/core.py`; continue scale/data/EMA/lr baseline accounting.
Use as the honesty anchor and negative-result reference.

### Track B — PS-ARC (Phase-Separated ARC, primary derived candidate)
Fixed phi, fixed pre-state input map `B` (identity/normalized initially), fixed
readout codebook initially; dense role-separated weights:
```
ingestion:   h_t = phi((h_{t-1} + B x_t) W_in^T)
autonomous:  h_t = phi(h_{t-1} W_comp^T)
```
Later: periodic K=2/3 compute matrices, optional small learned B only if budget
matched. Keep full BPTT, pre-state injection, intermediate readout times, EMA.
No explicit gates/attention in the first milestone.

Immediate requirements before claiming a win:
1. width-dependent lr/warmup/stability sweep at w724/w1024 (normal vs orthogonal
   init; lower lr than1e-3), validation-only selection — **w724 done (orth+lr1e-3
   selected, full seeds0/1 beats packed ARC both metrics both seeds, MAC0.712x,
   wall0.882x, still BPC loss vs matched TF and below context-majority)**;
   w1024 orth full epoch remains;
2. full-epoch paired-seed comparison at matched params/MAC vs packed ARC and
   matched/strong GPT; require both token and BPC improvement without seed collapse
   — w724 passes vs packed ARC, still BPC loss vs matched/strong GPT;
3. wall-time/latency benchmark; sequential Python loop currently erodes analytic
   MAC savings.
4. fix long-context collapse (state drift/phase schedule) before memory claims.

### Cross-track diagnostic — when can a stored difference return?

[Return-time study](../return_observability/README.md) (2027-01-01 addendum).
A [14-state construction](../return_observability/THEORY.md) inside Track A
can hide a distinction for six outputs and expose it on the seventh. Strong
feedback into the state that determines the next return can erase that
distinction. In paired synthetic runs, placing all short rollouts last improved
the first seven outputs but hurt extrapolation to steps 29–56. Include a
short/long alternating schedule as a control. These results do not establish
language-model gains or identify the circuit learned by dense training.

For Track B, pair histories differing in one early symbol. Use matching
distractors at lengths 5, 11, 33 and 64 and an identical final query. Compare
immediate vs delayed fixed readouts from **copies** of the ingestion state.
Measure early false differences where targets agree, separation at the query,
and future error after a controlled state swap. Compare to the same compute
spent repeating a single horizon. Log raw state norms alongside aligned
similarities. No autonomous branch is committed to the input stream. Keep the
width-stability milestone and require matched total training MAC, latency and
held-out BPC before changing the default.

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
