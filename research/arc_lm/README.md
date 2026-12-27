# ARC-LM v1: character-level language model on the ARC fixed-state dense recurrence

> **AUDIT NOTICE (2026-12-20, user architecture-deviation instruction):** every
> model and run in this directory is a **DERIVED architecture**, not Original
> ARC. It adds a learnable token embedding, sequential token injection into
> the carried state and a learnable vocabulary output head (v1 also uses GELU),
> and uses the fixed scalar readout only as a probe. Results here must never be
> cited as Original ARC capability. See `AUDIT_ORIGINAL_ARC_DEVIATIONS.md`.
> Compliant Original-ARC language work lives in `arc_lang_compliant_v1.py`.

Built 2026-12-20. Code: `arc_lm_v1.py`; results: `results/*.json`; checkpoints
(local only, not committed): `checkpoints/*.pt`.

## What this is

A language model whose recurrent backbone is the ARC method: a dense
self-connected state matrix `W`, synchronous updates `h <- gelu(h @ W.T)`,
one-shot token input injected into the state, and the fixed ARC readout
`(h[12]-h[13])/sqrt(2)` kept as a probe output. A linear decoder maps the
state to vocabulary logits (the decoder is not part of the ARC readout).
Character-level modeling of tiny Shakespeare (1,115,394 bytes, vocab 65,
public domain, fetched from the char-rnn repository), split 90/5/5
train/val/test; sequences of 128 characters, batch 32-64, Adam, gradient
clip 1.0, CUDA (RTX 3080 Laptop, 16 GB).

Distillation ("蒸留"): a 2-layer Transformer teacher (d128, 4 heads,
314,689 params) trained with cross-entropy; the ARC student is then trained
with `(1-alpha)*CE + alpha*KL(teacher_T || student_T)*T^2`, T=2, alpha in
{0.5, 0.1}. Only output logits are distilled (no hidden-state targets).

## Measured results (val/test bits per character; lower is better)

| Model | Params | Steps | lr | val bpc | test bpc |
|---|---:|---:|---:|---:|---:|
| TF teacher d128 (2 layers) | 314,689 | 3,000 | 3e-4 | 2.234 | 2.493 |
| ARC w128 CE | 33,089 | 2,000 | 3e-3 | 2.468 | 2.648 |
| ARC w128 KD alpha .5 | 33,089 | 2,000 | 3e-3 | 2.519 | 2.688 |
| ARC w128 KD alpha .1 | 33,089 | 2,000 | 3e-3 | 2.508 | 2.672 |
| ARC w256 CE | 98,881 | 1,500 | 3e-3 | 2.303 | 2.600 |
| ARC w256 KD alpha .1 | 98,881 | 1,500 | 3e-3 | 2.344 | 2.540 |
| ARC w512 CE | 328,769 | 1,000 | 3e-3 | 2.233 | 2.502 |
| ARC w512 CE k=2 | 328,769 | 1,000 | 1e-3 | 2.2246 | 2.4412 |
| ARC w512 CE k=3 | 328,769 | 1,000 | 1e-3 | 2.2466 | 2.4701 |
| ARC w512 KD alpha .1 | 328,769 | 1,000 | 3e-3 | 2.266 | 2.430 |
| ARC w1024 CE | 1,181,761 | 500 | 3e-3 | 2.258 | 2.493 |
| ARC w2048 CE | 4,460,609 | 500 | 3e-3 | DIVERGED (NaN) | DIVERGED |
| ARC w4096 CE | 17,309,761 | 200 | 3e-3 | DIVERGED (NaN) | DIVERGED |
| ARC w2048 CE | 4,460,609 | 500 | 1e-3 | **2.218** | 2.452 |
| ARC w2048 CE | 4,460,609 | 3,000 | 1e-3 | 2.381 | 2.733 |
| **ARC w2048 KD alpha .1** | 4,460,609 | 3,000 | 1e-3 | **2.172** | **2.348** |
| ARC w4096 CE | 17,309,761 | 200 | 5e-4 | 2.347 | 2.556 |
| ARC w14142 CE | 201,834,689 | 100 | 5e-4 | DIVERGED (NaN) | DIVERGED |
| ARC w14142 CE | 201,834,689 | 50 | 1e-4 | 2.713 | 2.812 |
| ARC-A2 w128 CE (learned c) | 34,113 | 2,000 | 3e-3 | 2.526 | 2.648 |

## Findings

- The ARC recurrence works as a language model backbone: at width 512 it
  matches the teacher's validation bpc (2.233 vs 2.234) and is close on test
  (2.502 vs 2.493) while using 1/5 of the teacher's sequential depth
  (128 ARC updates per sequence, no attention).
- Width scaling is positive through 512-2048 at a stable learning rate:
  val bpc 2.468 (w128) -> 2.303 (w256) -> 2.233 (w512) -> 2.218 (w2048).
- Larger widths are learning-rate sensitive: w2048 and w4096 diverge at
  lr 3e-3 and train at lr 1e-3 / 5e-4. This failure is preserved in
  `results/arc_w2048_ce.json` and `results/arc_w4096_ce.json` (NaN).
- Distillation is mixed at small scale but wins at the largest scale with
  longer training: KD improves test bpc at w256 (2.540 vs 2.600) and
  w512 (2.430 vs 2.502) but not validation bpc, and it does not help at
  w128. At w2048 with 3,000 steps KD is clearly best: val 2.172 / test 2.348
  vs CE 2.381 / 2.733, beating the teacher itself (2.234 / 2.493) on both.
  The CE runs overfit with longer training (w2048: val 2.218 at 500 steps ->
  2.381 at 3,000), while the soft targets regularize the KD student.
  The KL term dominates early training even at alpha 0.1.
- ARC steps per token `k`: k=2 and k=3 diverge (NaN) at lr 3e-3 (preserved in
  `results/arc_w512_ce_k2.json` / `_k3.json`), like larger widths. At lr 1e-3
  with w512 / 1,000 steps: k=2 val 2.2246 / test 2.4412, k=3 val 2.2466 /
  test 2.4701 - more iterations help up to k=2 and then degrade, and the
  k=1 comparison is lr-confounded (k=1 was run at lr 3e-3).
- Composing `k=2` with the best configuration (w2048, KD alpha .1, 3,000
  steps) required lr 5e-4: at lr 1e-3 the run diverges (NaN preserved in
  `results/probe_w2048_k2_kd_lr001.json`). Over seeds 1/2/3 it gives val
  2.1699 +/- 0.0017 and test 2.3445 +/- 0.0077 bpc (`aggregate.py`) vs k=1's
  2.1680 +/- 0.0028 / 2.3408 +/- 0.0058 - no improvement (within one std) at
  ~20% more wall time. The extra ARC iteration does not compose into a
  better best-configuration LM.
- Sequence length (DERIVED architecture, not Original ARC): repeating the
  best configuration at seq 256 (same lr 1e-3, 3,000 steps, seeds 1/2/3)
  is worse and unstable: s1 diverged (val bpc 8.2e26), s2 val 3.189 /
  test 3.285, s3 val 2.522 / test 2.639, vs seq 128's val 2.1680 +/- 0.0028
  / test 2.3408 +/- 0.0058. Longer sequences do not help at this learning
  rate.
- Seed replication of the best configuration (w2048, KD alpha .1,
  lr 1e-3, 3,000 steps; `aggregate.py`): seeds 1/2/3 give val bpc
  2.1708 / 2.1681 / 2.1651 (mean 2.1680, std 0.0028) and test bpc
  2.3417 / 2.3461 / 2.3346 (mean 2.3408, std 0.0058). The earlier seed-0
  run (val 2.1717 / test 2.3480) agrees within ~0.01 bpc. The best-config
  result is stable across seeds, not a single-seed fluke.
- The 200M-parameter configuration requested as an acceptable size
  (width 14,142 -> 201,834,689 params) is constructible and trains on this
  GPU without OOM (~3.6 s/step): it diverged at lr 5e-4 after 100 steps and
  produced val 2.713 / test 2.812 bpc after only 50 steps at lr 1e-4. It is
  a feasibility demonstration, not a competitive model: width needs a
  width-dependent learning rate, and 200M parameters on ~1M characters is
  data-limited (the small models already overfit: teacher val 2.234 vs
  test 2.493).

- A2 adaptive core (`arc_lm_v2.py`): the full ARC A2 correction (learned
  spline coefficients `c`) was ported to torch and verified against the
  frozen NumPy kernel in FP64 (max abs diff 4.4e-16, tolerance 1e-12). At
  width 128 / 2,000 steps it reached val 2.526 / test 2.648 bpc vs the GELU
  core's val 2.468 / test 2.648: neutral on test, slightly worse on
  validation, at ~10x the wall time (4,246 s vs 426 s) - the learned `c` did
  not improve the LM at this scale. Preserved as a neutral/negative result.

## Compliant Original-ARC language results (`arc_lang_compliant_v1.py` / `_v2.py`)

Fixed one-hot input, 7-10-time fixed scalar readout carrying a fixed binary
code of the next token, only W and c learned. Context 2, 5,000 steps, seed 0.
(The `study` field of the v2 result files reads `arc_lang_compliant_v1` -
an inherited label; the files are tagged `arc_compliant_ctx2_*`.)

| Code scheme | Bits | Params | Token acc | Bit MSE | bpc proxy |
|---|---:|---:|---:|---:|---:|
| binary | 7 | 17,940 | 0.227 | 0.621 | 4.809 |
| Gray | 7 | 17,940 | 0.239 | 0.630 | 4.913 |
| max-min Hamming | 7 | 17,940 | 0.243 | 0.767 | 5.747 |
| max-min Hamming | 10 | 17,940 | **0.307** | 0.807 | 5.747 |
| unigram reference (val) | - | - | - | - | 4.808 |

Code design raises token accuracy (binary .227 -> max-min 10-bit .307) but no
scheme beats the unigram bpc reference; the bit-code interface remains the
bottleneck. Single seed, one protocol.

Readout-time assignment (max-min 10-bit, ctx2, 5,000 steps): natural order
token acc .307 / bit MSE .807 / bpc 5.747; reversed .2995 / .806 / 5.672;
frequency-ordered .2990 / .811 / 5.688 (`arc_lang_compliant_v3.py`). The
assignment changes results only marginally; natural order is best on token
accuracy, reversed best on the bpc proxy. The frequency run first crashed
pre-learning on a 2-D `p1` shape (fixed to 1-D before its run).

c-regularization (max-min 10-bit, ctx2, natural order, 5,000 steps): no
regularization .307 / .807 / 5.747; c L2 0.01 .2940 / .809 / 5.789; c L1
1e-4 .3083 / .807 / 5.780 (`arc_lang_compliant_v4.py`). Regularizing c has no
material effect - consistent with the interface, not the adaptive
coefficients, being the limiting factor.

Longer context window (`arc_lang_compliant_v5.py`, max-min 10-bit, 5,000
steps): context 4 (input 260 dims, 69,680 params) gives token acc .3353 /
.3303 and bit MSE .758, bpc proxy 5.418 - better than context 2 (.307 / .807
/ 5.747) but still above the unigram 4.808 bpc reference. Context helps
monotonically (ctx 1 .122 -> ctx 2 .227 binary -> ctx 4 .335).

Learning principle (`arc_lang_compliant_v6.py`, ctx2, max-min 10-bit, 5,000
steps): training on the token NLL under the fixed nearest-code softmax
(sigma2 0.5) instead of bit MSE gives val bpc proxy 4.564 / test 4.603 -
the first compliant result below the unigram 4.808 reference - but token
acc .302 / .297 is unchanged and bit MSE is worse (.868 vs .807). The NLL
objective optimizes the decoding likelihood it is scored on; it does not
improve nearest-code accuracy. (The printed per-step loss is the kernel MSE
on the equivalent target, not the NLL itself.)

Spectral analysis (`arc_lang_compliant_v7.py` + `spectrum_analysis.py`,
5 seeds, ctx2, max-min 10-bit, MSE): the learned W has spectral norm
2.75-3.05, effective rank 92.8-95.0 (of 130), stable rank 24-30 and
condition number 10.4-20.8, while token accuracy varies only .3009-.3067.
No spectrum feature reaches |Spearman| > .6 with token accuracy or bpc
proxy (n=5, descriptive only) - spectrum geometry does not predict the
outcome in this sweep.

Controllability/reachability (`arc_lang_compliant_v8.py`, 3 seeds, per-bit):
linearized reachable-set metrics along the learned trajectory. Readout
reachability grows with readout time (mean 2.3 -> 125.9 at t=9) while
effective rank collapses (93 -> 12), and across 30 (bit, seed) pairs readout
reach correlates with per-bit accuracy at Spearman +.729 (max singular
+.717, effective rank -.690; readout time is a confounder and the 30 pairs
are not independent - descriptive only). Partial analysis
(`results/reach_partial_analysis.json`): controlling for readout time
by rank residuals drops the reach-accuracy Spearman to **.329**, while the
within-seed across-bit Spearman is .782 (identical ordering in all three
seeds). Most of the raw .729 is the shared time trend; the residual
reach-accuracy relation is weak.

3-seed replication (seeds 0-2, mean +/- sample std; `results/compliant_3seed_aggregate.json`): context 4 max-min 10-bit - token acc 0.3396 +/- 0.0056, bit MSE 0.7616 +/- 0.0035, bpc proxy 5.525 +/- 0.208; context 2 token NLL - token acc 0.2990 +/- 0.0063, bit MSE 0.871 +/- 0.005, bpc proxy 4.579 +/- 0.015 (below the unigram 4.808 reference on all three seeds: [4.564, 4.578, 4.594]).
Context 4 + token NLL combined (`arc_lang_compliant_v9.py`, 3 seeds, mean +/- sample std; `results/ctx4_nll_3seed_aggregate.json`): token acc 0.3490 +/- 0.0045, bit MSE 0.829 +/- 0.003, bpc proxy 4.170 +/- 0.018 - the best compliant configuration so far (below unigram 4.808; better than ctx4+MSE 5.525 and ctx2+NLL 4.579).
Cosine learning-rate annealing (`arc_lang_compliant_v11.py`, ctx4 + NLL, 3 seeds; `results/ctx4_nll_cosine_3seed_aggregate.json`): token acc 0.3550 +/- 0.0028, bit MSE 0.821 +/- 0.004, bpc proxy 4.117 +/- 0.024 vs constant lr .3490 +/- .0045 / .829 / 4.170 +/- .018 - annealing improves both token accuracy and bpc, supporting the view that the learning procedure (not the architecture) is the limiting factor.
Context 8 (`arc_lang_compliant_v10.py`, NLL, 3 seeds; `results/ctx8_nll_3seed_aggregate.json`): token acc 0.3192 +/- 0.0029, bit MSE 0.855, bpc proxy 4.361 +/- 0.034 (input 520 dims, 274,560 params) vs context 4's .3490 +/- .0045 / .829 / 4.170 +/- .018 - context scaling saturates at 4 and reverses at 8, so the interface side is also bounded; optimization (cosine annealing) remains the only measured lever.
10,000-step annealed training (`arc_lang_compliant_v11.py`, ctx4 + NLL + cosine, 3 seeds; `results/ctx4_nll_cosine_10k_3seed_aggregate.json`): token acc 0.4001 +/- 0.0058, bit MSE 0.804, bpc proxy 3.870 +/- 0.008 vs 5,000 steps .3550 +/- .0028 / .821 / 4.117 +/- .024. Doubling annealed training is the largest single measured gain so far (bpc -0.25), decisively supporting H_opt: the learning procedure, not the architecture or interface, is the current bottleneck.
20,000-step annealed training (3 seeds; `results/ctx4_nll_cosine_20k_3seed_aggregate.json`): token acc 0.4334 +/- 0.0012, bit MSE 0.794, bpc proxy 3.671 +/- 0.008 vs 10,000 steps .4001 +/- .0058 / .804 / 3.870 +/- .008 and 5,000 steps .3550 /.821 / 4.117. Gains continue but diminish (bpc -0.25 from 5k to 10k, -0.20 from 10k to 20k for double the compute), so the optimization-bound regime persists with a flattening curve.
Warmup + cosine at 10,000 steps (`arc_lang_compliant_v13.py`, 5% linear warmup, 3 seeds; `results/ctx4_nll_warmcosine_10k_3seed_aggregate.json`): token acc 0.4001 +/- 0.0030, bit MSE 0.805, bpc proxy 3.879 +/- 0.014 vs no-warmup .4001 +/- .0058 / .804 / 3.870 +/- .008 - warmup is neutral; the gain comes from total annealed steps, not the schedule shape.
Orthogonal-projection optimization (`arc_lang_compliant_v14.py`, W projected to the orthogonal group after every step, 3 seeds, 10,000 steps): token acc 0.3395 +/- 0.0044, bit MSE 0.819, bpc proxy 4.207 +/- 0.013 vs plain .4001 +/- .0058 / .804 / 3.870 +/- .008 - clearly worse. Constraining the spectrum removes useful computation: the learned non-orthogonal (ill-conditioned) structure of W is functional, not mere pathology.
Capacity padding test (`arc_lang_compliant_v15.py`, ctx4 + NLL + cosine, 10,000 steps, seed 0): padding the fixed input to 520 dims with constant channels (W 260x260 -> 520x520, 274,560 params, same task signal) gives token acc .3380 / bit MSE .842 / bpc proxy 4.301 vs the identical protocol at width 260 (.4067 / .802 / 3.862). Doubling parameter capacity without more optimization makes it worse: the system is optimization-bound, not capacity-bound.
Image generator (`arc_world_v1.py`, compliant Original ARC): fixed class one-hot input, 64-time fixed scalar readout = 64 pixels of an 8x8 image, only W (16x16) and c learned, 384 params, 2,000 steps. Mean pixel accuracy .9961 over 4 shape classes (circle/triangle/cross exact 1.0, square .9844); renders in results/arc_world_v1.json. A working generative model inside the Original ARC constraints, deterministic per class.
World model (`arc_world_v2.py`, compliant Original ARC): next-frame prediction for a dot moving with reflection on 8x8, input = fixed one-hot(position 64)+one-hot(direction 4) padded to 96, 64-time readout = next frame pixels, W+c only, 9,984 params, 2,000 steps. Next-frame pixel accuracy .9868 vs persistence .96875, exact-frame rate .1528 vs persistence 0.0 - the model beats the trivial world model on both measures.
Two-step video prediction (`arc_world_v4.py`, compliant Original ARC): 128-time readout = frames t+1 and t+2 (128 pixels), W+c only, 9,984 params, 2,000 steps. Frame t+1: pixel acc .9867 vs persistence .96875, exact rate .1577 vs 0. Frame t+2: pixel acc .9844 vs persistence .9736 but exact rate 0 vs persistence .1558 - the second frame degrades and loses exact-match to the trivial predictor (reflection makes the current frame recur after two steps). Error accumulation over two steps is visible.
Stochastic sampling (`arc_world_v5.py`, compliant image generator with fixed input noise, W+c only, 384 params): with a deterministically trained model, sample noise sigma .05 gives pixel acc .9023 and unique-image fraction .727, sigma .1 gives .8264 / .953, sigma .2 gives .7747 / .988 - diverse samples but brittle. Training with input noise 0.10 trades diversity for robustness: at sample sigma .1 pixel acc stays .9838 while unique fraction is only .164 (the model learns noise invariance). So input noise does turn a deterministic rule into stochastic generation, with a measured robustness-vs-diversity tradeoff.
Two-frame history input (`arc_world_v6.py`, compliant Original ARC): input = one-hot(current dot position) + one-hot(previous position) padded to 144, no explicit direction, next-frame 64-bit readout, W+c only, 21,888 params, 2,000 steps. Pixel acc .9865 and exact-frame rate .1377 vs the single-frame direction-given model .9868 / .1528 and persistence .96875 / 0. History input is redundant here: it recovers direction from two frames but adds nothing over the explicit direction code, at 2.2x the parameters.
200M stabilization (DERIVED architecture, width 14,142 = 201,834,689 params): 100-step runs are stable at lr 3e-5 (val bpc 2.550 / test 2.634) and lr 1e-4 (val 2.512 / test 2.634), while lr 5e-4 diverged within 100 steps and lr 1e-4 had previously been verified only for 50 steps. Stable 200M training therefore needs lr <= 1e-4; quality is still data-limited (100 steps only).
40,000-step annealed training (3 seeds; `results/ctx4_nll_cosine_40k_3seed_aggregate.json`): token acc 0.4514 +/- 0.0014, bit MSE 0.794, bpc proxy 3.533 +/- 0.006 vs 20k .4334 /.794 / 3.671, 10k .4001 / .804 / 3.870 and 5k .3550 / .821 / 4.117. The curve keeps descending but with clear diminishing returns (bpc deltas -0.25, -0.20, -0.14 for 5k->10k->20k->40k), so the optimization-bound regime continues toward a plateau.
Memory-capacity play (`arc_world_v7.py`, compliant Original ARC): K random 64-bit patterns stored in one width-32 model (1,280 learned values), 2,000 steps. Exact-pattern reproduction: K=2 1.000 (128 bits), K=4 .50 (256 bits), K=8 .125 (512 bits), K=16 .000 (1,024 bits); pixel accuracy 1.000/.9922/.9590/.8389. The parameter set behaves as a bounded memory/context window with a sharp capacity saturation, quantitatively supporting the 'parameters as context' view.
Init-scale play (`arc_world_v8.py`, compliant Original ARC, K=4 memory task, 3 seeds per scale): exact-pattern rate is 0.000 at init scale alpha 0.25 (pixel .7214), 0.000 at 0.5 (.9102), .583 +/- .382 at 1.0 (.9935) and 0.000 at 2.0 (.5326). Learning is sharply sensitive to the initial parameter scale - the orthogonal scale is a narrow working point - and even there the seed spread is large (.58 +/- .38), consistent with the 'initial value = prompt' view: the initial parameter state strongly constrains what is learned.
Memory capacity vs width (`arc_world_v9.py`, compliant Original ARC, identical patterns, 2,000 steps, one seed): exact-pattern rate is 0/0 at width 16 (384 params), .125/0 at width 32 (1,280), 0/.312 at width 64 (4,608) for K=8/16. Capacity does not scale monotonically with parameter count at this scale - width 64 is worse at K=8 but better at K=16 than width 32 - so the 'more parameters = larger context window' relation is not clean here; optimization and initialization effects dominate (consistent with the init-scale spread .583 +/- .382). Single seed, descriptive only.
Memory capacity vs width, 3 seeds (`arc_world_v10.py`, compliant Original ARC, identical patterns, 2,000 steps): exact-pattern mean +/- std is w16 0.000/0.000 (params 384), w32 .042 +/- .072 / 0.000 (1,280), w64 .333 +/- .577 / .312 +/- .125 (4,608) for K=8 / K=16. With seed noise averaged, capacity does grow with parameter count at K=16 (0 -> 0 -> .312), but the seed spread is very large (w64 K=8 spans 0..1 across 3 seeds), so the 'more parameters = larger context window' relation holds on average and is highly variable per seed - consistent with the init-scale finding.
Hebbian/data-derived initialization (`arc_world_v11.py`, compliant Original ARC, K=4 memory, width 32, 3 seeds each, 2,000 steps): W0 = polar(X^T Y) (orthogonal, aligned with the input-target association subspace) gives exact-pattern rate .250 +/- .250 vs random orthogonal .583 +/- .382 (pixel .9414 vs .9935). The data-derived init does not help on average - the two overlap within one std and the seed variance dominates - so the 'initial value = prompt' effect is not improved by a simple association-based prompt at this scale.
Width-64 with lower lr and longer training (`arc_world_v12.py`, compliant Original ARC, 3 seeds, lr 3e-4, 5,000 steps): exact-pattern rate is .917 +/- .144 for K=8 (pixel .9974) and .667 +/- .577 for K=4, vs .333 +/- .577 for K=8 at lr 1e-3 / 2,000 steps. Lowering the learning rate and training longer raises capacity dramatically - the earlier huge seed spread was mostly optimization failure, not a capacity limit - though per-seed variance remains large at this scale.
Learning-rate sweep at width 64, K=8, 5,000 steps (`arc_world_v13.py`, compliant Original ARC, 3 seeds per lr; the 3e-4 cell reuses the stored v12 rows): exact-pattern rate is .917 +/- .144 at lr 1e-3 (pixel .9987), .917 +/- .144 at 3e-4 (.9974) and .125 +/- .125 at 1e-4 (.9694). Capacity saturates at ~7.5 of 8 patterns for a broad stable lr band (3e-4 to 1e-3); 1e-4 is under-trained. The earlier .333 reading at 2,000 steps was an optimization artifact, confirming that capacity readings need an adequate lr x step budget.
Capacity vs width at an adequate optimization budget (`arc_world_v14.py`, compliant Original ARC, lr 3e-4, 5,000 steps, 3 seeds; w64/K8 reused from v12): exact-pattern mean +/- std is w16 0.000 / 0.000 (384 params), w32 0.000 / 0.000 (1,280), w64 .917 +/- .144 / .188 +/- .108 (4,608) for K=8 / K=16, with pixel accuracies .75/.69, .91/.83 and .997/.974. Once optimization is no longer the confound, capacity is sharply width-gated: only width 64 reproduces whole 64-bit patterns, so stored bits do scale with parameter count through a threshold rather than smoothly.
Width 128 at the adequate budget (`arc_world_v15.py`, compliant Original ARC, lr 3e-4, 5,000 steps, 3 seeds, 17,024 params): exact-pattern rate .458 +/- .443 for K=16 and .729 +/- .178 for K=32 (pixel .9792 / .9958). The K=16 capacity curve keeps rising with width (w16 0, w32 0, w64 .188, w128 .458) and is not saturated at width 128; the K=16 < K=32 inversion reflects the very large seed spread, not a real capacity inversion.
Width 128, K=16 with 6 seeds (`arc_world_v16.py`, compliant Original ARC, lr 3e-4, 5,000 steps; seeds 0-2 reused from v15, 3-5 new): exact-pattern rate .688 +/- .379 (pixel .9888) vs .458 +/- .443 with 3 seeds. The mean rises but the spread remains very large - individual seeds range from failing to reproduce any pattern to reproducing all - so capacity at this width is high on average and strongly seed-dependent.
World-model 3-seed replication (`arc_world_v18.py`, compliant Original ARC, width 96, 2,000 steps; `results/world_model_3seed_aggregate.json`): pixel accuracy 0.9858 +/- 0.0010 and exact-frame rate 0.0894 +/- 0.0612 vs persistence .96875 / 0. The next-frame model beats persistence on pixels on every seed and produces exact frames on every seed (persistence never does), though the exact rate is strongly seed-dependent.
Width 256 at the adequate budget (`arc_world_v19.py`, compliant Original ARC, lr 3e-4, 5,000 steps, 3 seeds, 67,072 params; `results/arc_world_v19_aggregate.json`): exact-pattern rate is .667 +/- .577 for K=16 and .667 +/- .577 for K=32, but the outcomes are **bimodal** - every run is either a perfect 1.000 (pixel 1.000) or a complete 0.000 (pixel ~.57-.59). The mean is therefore not representative of a typical run. Compared with width 128 (K=16 .688 +/- .379), width 256 does not raise the average; instead the all-or-nothing character sharpens. The K=16 mean is not higher, so the width-256 measurement does not locate a clean capacity threshold - capacity at these widths is dominated by whether a given seed finds the exact solution at all.
Normalized constant padding (`arc_world_v20.py`, compliant Original ARC, padding 0.5/sqrt(width), width 256, lr 3e-4, 5,000 steps, 3 seeds; `results/arc_world_v20_aggregate.json`): exact-pattern rate is .875 +/- .217 for K=16 and .948 +/- .048 for K=32, vs .667 +/- .577 / .667 +/- .577 with padding 0.5. Per seed the change is mixed in direction (K16 seed1 0->1, K16 seed2 1->.625, K32 seed2 0->1) but the bimodal all-or-nothing pattern largely disappears and both means rise with much smaller spread. Part of the earlier bimodality was an input-scale artifact of the growing constant channels, not pure capacity - the input code's normalization matters as much as the parameter count.
Normalized-padding width curve (`arc_world_v20.py`, compliant Original ARC, padding 0.5/sqrt(width), lr 3e-4, 5,000 steps, 3 seeds; `results/arc_world_v20_width_curve_aggregate.json`): exact-pattern rate for K=16 is 0.000 at w16 (384 params), 0.000 at w32 (1,280), .333 +/- .196 at w64 (4,608), .833 +/- .096 at w128 (17,024) and .875 +/- .217 at w256 (67,072); for K=8 it is 0.000 / 0.000 / .833 +/- .072 / .833 (w16-128). On a consistent input scale the capacity threshold is located: exact 64-bit reproduction begins between width 32 and 64 (~1-5k parameters) and saturates by width 128, confirming threshold-like growth of stored bits with parameter count once input normalization and optimization budget are controlled.
K=32 capacity curve completed (`arc_world_v20.py`, normalized padding, lr 3e-4, 5,000 steps, 3 seeds): exact-pattern rate is 0.000 at w64 (4,608 params), .667 +/- .208 at w128 (17,024) and .948 +/- .048 at w256 (67,072). The higher-K curve shifts right as expected - K=32 needs width >=128 for exact reproduction - while the low-K threshold sits between width 32 and 64.
Image-generator 3-seed replication (`arc_world_v21.py`, compliant Original ARC, 384 params, 2,000 steps; `results/arc_world_v21_aggregate.json`): mean pixel accuracy is .9766 +/- .0338 (per seed .9961 / .9375 / .9961) with exact-image rates per class circle .33, square .33, triangle .67, cross .67. The earlier single-seed .9961 was optimistic: one seed degrades to .9375 (the square collapses). The generator works on average but is seed-sensitive, like every other compliant model in this series.
Width 128, K=8 (normalized padding, `arc_world_v20.py`, lr 3e-4, 5,000 steps, 3 seeds): exact-pattern rate .708 +/- .505 (per seed .125 / 1.000 / 1.000, pixel .9668 / 1.000 / 1.000), completing the K=8 curve: 0.000 (w16) -> 0.000 (w32) -> .833 +/- .072 (w64) -> .708 +/- .505 (w128). The mean dips because width 128 turns strongly bimodal - one seed fails completely while two are perfect - so the K=8 curve saturates around width 64 in the mean and does not monotonically improve at 128.
200M long stable run (DERIVED architecture, width 14,142 = 201,834,689 params, lr 1e-4, 500 steps, 1,312 s): val bpc 2.2276 / test 2.4442, improving steadily from the 100-step run (2.512 / 2.634) and the 50-step run (2.713 / 2.812) and approaching the small-model best (2.168 / 2.341). At this learning rate the 200M configuration trains stably; quality is still limited by the tiny data set and short budget.
80,000-step annealed training (3 seeds; `results/ctx4_nll_cosine_80k_3seed_aggregate.json`): token acc 0.4720 +/- 0.0016, bit MSE 0.794, bpc proxy 3.449 +/- 0.011 vs 40k .4514 +/- .0014 / .794 / 3.533 +/- .006, 20k .4334 / 3.671, 10k .4001 / 3.870, 5k .3550 / 4.117. The curve is still descending but strongly saturating (bpc deltas -0.25, -0.20, -0.14, -0.08 per doubling), so the optimization-bound regime is approaching its plateau.
Context 1 with token NLL (`arc_lang_compliant_v10.py`, 3 seeds, max-min 10-bit, 5,000 steps; `results/ctx1_nll_3seed_aggregate.json`): token acc .2003 +/- .0220 (val) and .1972 +/- .0232 (test), bit MSE .9391, bpc proxy 5.161 +/- .0012. Context length helps monotonically under NLL: ctx1 .2003 -> ctx2 .2990 -> ctx4 .3490 (5k budget), with context 1 (bigram) far above the unigram bpc reference 4.808 only in the wrong direction.
Context 3 with token NLL (`arc_lang_compliant_v10.py`, 3 seeds, max-min 10-bit, 5,000 steps; `results/ctx3_nll_3seed_aggregate.json`): token acc .3389 +/- .0043 (val) and .3300 +/- .0055 (test), bit MSE .8393, bpc proxy 4.2966 +/- .0286. The NLL context series is now complete and monotone at 5k: ctx1 .2003 -> ctx2 .2990 -> ctx3 .3389 -> ctx4 .3490, with diminishing returns per added context token.
K=32 low-width cells (`arc_world_v20.py`): width 32 gives exact 0.000 +/- 0.000 (pixel .7780), extending the flat zero region; width 16 at K=32 is structurally infeasible because the fixed one-hot input code needs width >= K. The K=32 capacity threshold therefore sits between width 64 (0.000) and width 128 (.667).
Image generator at 5,000 steps (`arc_world_v22.py`, compliant, 384 params, 3 seeds; `results/arc_world_v22_aggregate.json`): mean pixel accuracy .9219 +/- .0870 (per seed .8281 / .9375 / 1.0000) vs .9766 +/- .0338 at 2,000 steps - more optimization did not improve the generator on average (one seed degrades to .8281), so its limiting factor is seed-dependent optimization, not step budget.
Context 2 with token NLL at 10,000 steps (`arc_lang_compliant_v10.py`, 3 seeds; `results/ctx2_nll_10k_3seed_aggregate.json`): token acc .3129 +/- .0058 (val) and .3068 +/- .0075 (test), bit MSE .8747, bpc proxy 4.5176 +/- .0126 - a small gain over the 5,000-step context-2 result (.2990 +/- .0063), still clearly below context 4 at the same 10,000-step budget (.4001 +/- .0058). The context-4 advantage holds at the larger budget.
K=64 at width 128 (`arc_world_v20.py`, normalized padding, lr 3e-4, 5,000 steps, 3 seeds): exact-pattern rate .2396 +/- .0786 (per seed .3125/.15625/.25, pixel .9806) - far from full memorization, so width 256 remains the test of whether width is the binding constraint for K=64.
K=64 at width 256 (`arc_world_v20.py`, normalized padding, lr 3e-4, 5,000 steps, 3 seeds): exact-pattern rate .6719 +/- .2253 (per seed .859/.734/.422, pixel .9892). The K=64 curve is now w128 .2396 -> w256 .6719, extending the threshold-type capacity scaling to the largest measured K.
Lorenz context 8 (`arc_world_v23.py`, 3 seeds, 2,000 steps; `results/arc_world_v23_ctx8_aggregate.json`): val token acc .5778 +/- .0061, test .5521 +/- .0020, test bpc 2.3709, vs persistence .4075. Context 8 does not improve on context 4 (.5658 test) - consistent with the language result that context 8 is worse than context 4 - though it still clearly beats persistence.
K=64 at width 64 (`arc_world_v20.py`, normalized padding, lr 3e-4, 5,000 steps, 3 seeds): exact 0.000 +/- 0.000 (pixel .8580). The K=64 curve is w64 0.000 -> w128 .2396 -> w256 .6719, so its 50% threshold lies above width 128.
K=8 capacity ladder extended to widths 448 and 896 (`results/arc_world_v20_w448_K8_s0.json`, `arc_world_v20_w896_K8_s0.json`, normalized padding, 5,000 updates, single seed 0): exact-pattern rate 1.000 and pixel accuracy 1.000 at both widths (stored bits 512; learned values 204,288 / 809,984), so K=8 is saturated above width 128 (w224/w448/w896 all 1.000 at seed 0). Only K=8 seed 0 was measured at these two widths. Note: the committed w448/w896 JSON headers still carry stale `widths`/`limits` boilerplate from the old 16/32/64 configuration; the row fields (width/K/seed/exact/pixel) are the measured values and `arc_world_v20.py` metadata was corrected for future runs.
Lorenz context-4 3-seed replication (`arc_world_v23.py 4 {seed}`, 2,000 steps; `results/arc_ctx4_3seed_aggregate.json`): val token acc .5764 +/- .0102, test .5568 +/- .0131 (per seed .5658/.5628/.5418), test bpc 2.3616 +/- .0568 - the single-seed .5658 is confirmed within noise and every seed beats persistence (.4075). Context 4 remains at least as good as context 8 (.5521 +/- .0020) for the chaotic series.
k-step sweep, context 4 + token NLL, 5,000 steps, 3 seeds (`aggregate_ksweep.py` protocol check; `results/ctx4_nll_k2_3seed_aggregate.json`): k=2 gives val token acc .3443 +/- .0060, test .3350 +/- .0063, bpc 4.2119 +/- .0173 vs k=1 val .3490 +/- .0045, bpc 4.1698 +/- .0173 - slightly worse on every metric. k=3 gives val token acc .3463 +/- .0151, bpc 4.1948 +/- .0756 (3 seeds). k=1/k=2/k=3 are all flat within seed noise (.3490/.3443/.3463) - extra synchronous ARC iterations per token do not help this interface.
Output multiplexing, 13 bits (`arc_lang_compliant_v10.py --bits 13`, ctx4 + NLL, 5,000 steps, 3 seeds; `results/ctx4_nll_bits13_3seed_aggregate.json`): val token acc .3788 +/- .0015, test .3727 +/- .0013, bpc 4.1333 +/- .0210 vs 10 bits .3490 +/- .0045 / 4.170. More readout times (13 instead of 10) improve token accuracy at similar bpc - the number of scalar output channels is a real lever, unlike extra iterations per bit (the flat k sweep).
Step-loop LM tuning (`arc_step_lm_v1.py`, each ARC step's fixed readout is also the next step's input, 1,000 steps, derived architecture): width 64 at lr 3e-3 gives val 2.974 / test 3.004 bpc, better than width 64 at lr 1e-3 (3.046 / 3.065 at 2,000 steps); width 128 diverges to NaN at both lr 1e-3 and 3e-3 (preserved). As elsewhere in this series, larger width needs a much lower learning rate, and the feedback loop is neutral to slightly negative at width 64 (fb off 3.009 vs on 3.046).
Step-loop LM, width 64 lr 3e-3, 3 seeds (`arc_step_lm_v1.py`, 1,000 steps; `results/stepLM_w64_lr003_3seed_aggregate.json`): val bpc 2.981 +/- 0.023, test 3.017 +/- 0.024. Width 128 diverged at every tested lr (1e-4, 1e-3, 3e-3) - a width-specific instability, not a learning-rate choice, which is the main open obstacle for this step-loop architecture.
Step-loop LM inner-step reduction (`arc_step_lm_v1.py --inner 4`, width 128, lr 1e-3, 1,000 steps, feedback on, single seed): val 2.733 / test 2.794 bpc - stable, and better than width 64 with 10 inner steps (2.982 / 3.017). The width-128 divergence was amplification-driven by the 10-step nonlinear composition, as hypothesized; fewer inner steps stabilize and improve it. Inner {2,8} sweep running.
Step-loop LM spectral constraint (`arc_step_lm_v2.py --spectral-rho 1.0`, width 128, inner 4, lr 1e-3, 1,000 steps, single seed): val 4.457 / test 4.472 bpc - much worse than the unconstrained 2.733 / 2.794. Hard spectral control is harmful here (as orthogonal projection was in the Original-ARC series): the learned spectral growth is functional, so the stability fix must come from the step composition, not from constraining W.
Step-loop LM inner-step sweep at width 128 (lr 1e-3, 1,000 steps, feedback on): inner 2 gives val 2.709 / test 2.772 bpc, inner 4 2.733 / 2.794, inner 8 2.815 / 2.847, inner 10 diverges. In the stable region fewer inner steps are both faster and better, so the optimal step-loop setting is width 128, inner 2. The 10-step divergence is amplification-driven, confirming the roadmap hypothesis.
Step-loop LM width scaling with the stable rule (inner 2, lr 1e-3, 1,000 steps, single seed): val bpc 2.709 at width 128, 2.467 at width 256 (inner 4: 2.513), 2.344 at width 512 (test 2.502) - monotone improvement with width once the inner-step count is small. This is the first configuration in the step-loop series where more parameters clearly help, and it is the basis for scaling corpus and width further.
Step-loop LM, width 512 inner 2, 3 seeds (`arc_step_lm_v1.py`, 1,000 steps; `results/stepLM_w512_in2_3seed_aggregate.json`): val bpc 2.330 +/- 0.013, test 2.488 +/- 0.012 - the best step-loop result, stable across seeds and clearly better than width 128 inner 2 (2.709 / 2.772), confirming monotone width scaling under the inner-2 rule.
Step-loop width scaling (inner 2, 1,000 steps): val bpc 2.329 at w512 (3 seeds), 2.264 +/- 0.010 at w1024 (3 seeds, test 2.438), and 2.257 at w2048 (seed 0 only, test 2.458) - scaling is monotone but clearly saturating between width 1,024 and 2,048, so further gains must come from the corpus and the interface rather than raw width. `results/stepLM_width_scaling_aggregate.json`.
Larger corpus (`arc_step_lm_enwik8.py`, enwik8 first 10MB, step-loop width 1,024 inner 2, 1,000 steps, seed 0): val 2.496 / test 2.548 bpc with 5,363,766 params - the same stable rule trains on a 10x larger corpus; the higher bpc than Shakespeare (2.254 / 2.445) reflects the larger byte vocabulary and harder text. Data files stay gitignored.
20MB enwik8 slice, width 1,024 inner 2, seed 0 (`arc_step_lm_enwik8_20m.py`): val bpc 2.548 (1k) -> 2.365 (5k) -> 2.329 (10k) -> 2.317 (20k) and test 2.389 -> 2.199 -> 2.167 -> 2.155. A separate 3-seed 5,000-step run gives val 2.3693 +/- .0038 / test 2.2045 +/- .0066 (`results/stepLM_enwik8_20m_5k_3seed_aggregate.json`). The 20MB test split differs from the 10MB one, so cross-corpus test comparison is confounded. The learning-amount lever keeps helping at every scale but flattens: deltas shrink from -0.05 (1k->5k) to -0.012 (10k->20k).
20MB enwik8 slice, width 2,048 inner 2, seed 0 (`arc_step_lm_enwik8_20m.py`, 15,534,796 params): val bpc 2.340 (5k) -> 2.287 (20k) -> 2.267 (40k), test 2.172 -> 2.111 -> 2.101 (`results/stepLM_enwik8_20m_w2048_in2_curve_aggregate.json`). Width 2,048 beats width 1,024 at every matching step count (5k val 2.340 vs 2.365; 20k val 2.287 vs 2.317), so width and training amount are both still helping, while the 20k->40k test delta (-0.009) shows steep diminishing returns. Single seed per point.
Seed replication of the width-2,048 20k point (`stepLM_enwik8_20m_w2048_in2_20k_s1.json`, `..._s2.json`): **both seed 1 and seed 2 diverged to NaN** at lr 1e-3 over 20,000 steps (0 usable bpc each) - only seed 0 survives, so the seed-0 width-2048 curve is not a seed-robust width gain. This is a preserved negative result; the width-2048 rule needs a lower learning rate or clipping/warmup to be seed-stable. Verified against JSON artifacts by `verify_new_results.py` (25/25 checks).
Halving the learning rate fixes it at 5,000 steps (`stepLM_enwik8_20m_w2048_in2_5k_lr0005_s0/s1/s2.json`, lr 5e-4): all 3 seeds are finite and strong - val bpc 2.2635 +/- 0.0036, test 2.0935 +/- 0.0096 (`results/stepLM_enwik8_20m_w2048_in2_5k_lr0005_3seed_aggregate.json`; per-seed val 2.2595 / 2.2666 / 2.2645, test 2.0858 / 2.1043 / 2.0904), far better than the lr 1e-3 5k seed-0 point (2.340 / 2.172) and the w1024 lr 1e-3 5k 3-seed point (2.369 / 2.205). Lower lr both stabilizes the divergent seeds and trains much more effectively at this budget; 20k-step confirmations at lr 5e-4 are running.
lr 5e-4 learning amount at width 2,048, 3 seeds 0-2 (`results/stepLM_enwik8_20m_w2048_in2_20k_lr0005_3seed_aggregate.json`): 20k steps gives val **2.1942 +/- 0.0025** / test **2.0127 +/- 0.0021** bpc (per-seed val 2.1957 / 2.1913 / 2.1955, test 2.0134 / 2.0103 / 2.0143), improving over 5k lr 5e-4 seed 0 (2.2595 / 2.0858) by -0.064 / -0.072 and over 20k lr 1e-3 seed 0 (2.2869 / 2.1107) by -0.091 / -0.097. All three seeds are finite and very close; unlike lr 1e-3 (where seeds 1-2 diverged to NaN), lr 5e-4 is seed-robust at 20k.
lr 5e-4 40k steps seed 0 (`results/stepLM_enwik8_20m_w2048_in2_40k_lr0005_s0.json`): val **2.1649** / test **1.9827** bpc, wall 11,487s. Compared with 20k lr5e-4 seed0 (2.1957 / 2.0134) improvement is -0.0309 / -0.0307; vs 40k lr1e-3 seed0 (2.2672 / 2.1012) -0.1023 / -0.1185. It now slightly beats the 1-seed TF d384 20k (2.1693 / 1.9954) on bpc but uses 3.16x params, 3.59x MAC/token and ~16.9x wall (11,487s vs 680s); it remains worse than TF d768 20k (2.0728 / 1.8933) and final efficiency/speed targets stay unmet.
Byte-level (standard enwik8 vocab 256) step-loop LM (`arc_step_lm_bytes_v1.py`): w2048 inner2 5k lr5e-4 seed0 (`results/stepLM_bytes_20m_w2048_in2_5k_lr0005_s0.json`) has params **5,259,520** (vs char-level 15,534,796, -66.1%), MAC/token **8,912,896** (vs 14,049,280, -36.6%), val **2.2521** / test **2.1168** bits-per-byte, wall 1,118s. bpc is now standard bits/byte; char-level and byte-level splits/token units differ slightly so this is not a pure same-unit comparison. w1024 byte-level 5k lr5e-4 s0 (`results/stepLM_bytes_20m_w1024_in2_5k_lr0005_s0.json`): params **1,581,312**, MAC/token **2,359,296**, val **2.3029** / test **2.1704** bpb, wall 1,093s; w2048 is -0.0508/-0.0536 better at 3.33x params and 3.78x MAC. Same-vocab byte-level Transformer baseline (`tf_baseline_bytes_v1.py`, vocab 256, params **2,983,680**, MAC/token **2,949,120** at ctx64): 5k steps lr3e-4 s0 (`results/tf_bytes_d384_L2_ff1024_ctx64_5k_s0.json`) val **2.3798** / test **2.2593** bpb, wall 80.5s. At matched 5k steps both byte-level step-LM widths beat it on bpc: w2048 by **-0.1277 / -0.1425** with 1.763x params, 3.022x MAC/token and 13.9x wall; w1024 by **-0.0769 / -0.0889** with **0.530x params** and **0.800x MAC/token** but 13.6x slower wall. TF bytes 20k (`results/tf_bytes_d384_L2_ff1024_ctx64_20k_s0.json`) reaches val **2.1419** / test **1.9978** in 535.7s. Matched 20k-step byte-level step-LM w1024 (`results/stepLM_bytes_20m_w1024_in2_20k_lr0005_s0.json`): val **2.2051** / test **2.0704** bpb, wall 3,902.8s — **+0.0631 / +0.0727 bpc worse** than TF bytes 20k, with **0.530x params** and **0.800x MAC/token** but **7.28x slower wall**. Matched 20k w2048 (`results/stepLM_bytes_20m_w2048_in2_20k_lr0005_s0.json`): val **2.1762** / test **2.0376** bpb, wall 4,002.0s — **+0.0343 / +0.0398 worse** than TF bytes 20k with **1.763x params**, **3.022x MAC/token**, **7.47x slower wall**; it is −0.0289 / −0.0328 better than w1024 at 3.33x params and 3.78x MAC. Accounting: `bytes_accounting.py` / `results/bytes_accounting.json`; final targets still all false (params≤0.1x, MAC≤0.1x, speed≥3x). Preliminary byte-level CPU latency benchmark (`inference_speed_bench_bytes.py`, `results/inference_speed_bench_bytes.json`; random weights, CPU single thread, batch1 seq64, not equal-quality): TF bytes d384 0.01162s/batch vs step-LM w1024 0.06463s (TF **5.56x faster**) and w2048 0.16904s (TF **14.55x faster**). Gap analysis ([target gap](TARGET_GAP_ANALYSIS.md), `target_gap_analysis.py`): accounting-wise params/MAC ≤0.1x vs byte TF d384 would require width ≤325 (w320: params .0902x, MAC .0972x; w256 .0667x both), while speed ≥3x needs a 16.7x (w1024) / 43.7x (w2048) speedup. **Narrow-width test**: w320 5k gives val **2.5559** / test **2.4372** bpb, worse than TF bytes 5k (2.3798/2.2593) by **+0.1761 / +0.1779** (wall 903.9s vs 80.5s, 11.2x slower) despite meeting the accounting .1x params/MAC ratio; w512 5k gives **2.4112 / 2.2854** (+0.0314/+0.0262 worse than TF bytes 5k; wall 912.1s, 11.3x slower). Narrow accounting-compliant widths fail equal-quality badly. **Cosine-lr test** ([accounting](bytes_accounting.json)): cosine 20k (lr 5e-4→5e-5) improves constant-lr 20k substantially: w1024 **2.0888 / 1.9343** bpb (constant 2.2051/2.0704; TF bytes 20k 2.1419/1.9978 → **−0.0531 / −0.0635 better** at 0.530x params/0.800x MAC, wall 5,351.5s vs 535.7s, 9.99x slower) and w2048 **2.0105 / 1.8601** (constant 2.1762/2.0376; TF bytes 20k → **−0.1315 / −0.1377 better**, 1.763x/3.022x, 5,444.8s, 10.16x slower). **Narrow cosine 20k**: w320 **2.3971 / 2.2679** (vs TF bytes 5k 2.3798/2.2593 → **+0.0173 / +0.0086 worse**; vs TF bytes 20k 2.1419/1.9978 → **+0.2551 / +0.2701 worse**; 0.090x/0.097x params/MAC; wall 5,792.9s, 72.0x slower) and w512 **2.2372 / 2.0951** (vs TF bytes 5k → **−0.1426 / −0.1642 better**; vs TF bytes 20k → **+0.0953 / +0.0973 worse**; 0.177x/0.222x; wall 5,820.1s, 72.3x slower). **Cosine 40k**: w320 **2.3360 / 2.1998** (vs TF bytes 20k **+0.1941 / +0.2020 worse**; 0.090x/0.097x; wall 11,756.2s, 21.94x slower) and w512 **2.1816 / 2.0384** (vs TF bytes 20k **+0.0397 / +0.0406 worse**; 0.177x/0.222x; wall 11,817.4s, 22.06x slower) — longer training does not make target-compliant widths competitive. **Cosine-lr test** ([accounting](bytes_accounting.json)): cosine 20k (lr 5e-4→5e-5) improves constant-lr 20k substantially: w1024 **2.0888 / 1.9343** bpb (constant 2.2051/2.0704; TF bytes 20k 2.1419/1.9978 → **−0.0531 / −0.0635 better** at 0.530x params/0.800x MAC, wall 5,351.5s vs 535.7s, 9.99x slower) and w2048 **2.0105 / 1.8601** (constant 2.1762/2.0376; TF bytes 20k → **−0.1315 / −0.1377 better**, 1.763x/3.022x, 5,444.8s, 10.16x slower). **3-seed confirmation (seeds 0–2) for w1024 cosine 20k**: val **2.0913 ± 0.0026** / test **1.9334 ± 0.0021** bpb (mean wall 4,492.3s), still beating TF bytes 20k by **−0.0506 / −0.0644** (mean wall 8.39x slower). **3-seed confirmation (seeds 0–2) for w1024 cosine 20k**: val **2.0913 ± 0.0026** / test **1.9334 ± 0.0021** bpb (mean wall 4,492.3s, 8.39x slower than TF bytes 20k), still beating TF bytes 20k by **−0.0506 / −0.0644**. **GPU random-weight timing** (`inference_speed_bench_bytes_gpu_b1.json`, batch1 seq64): TF bytes d384 0.00476s vs step-LM w1024 0.10390s (TF **21.84x faster**) and w2048 0.09351s (TF **19.66x faster**); batch32 GPU: 22.27x/19.96x. All final targets remain unachieved, especially speed (CPU 5.56x/14.55x slower; GPU 21.84x/19.66x slower).
56x/14.55x slower; GPU 21.84x/19.66x slower).

Width comparison at matched lr 5e-4, 5k steps, 3 seeds 0-2 (`results/stepLM_enwik8_20m_w1024_in2_5k_lr0005_3seed_aggregate.json`): width 1,024 gives val 2.3199 +/- 0.0032 / test 2.1469 +/- 0.0040 bpc (per-seed val 2.3203 / 2.3229 / 2.3165, test 2.1467 / 2.1510 / 2.1431) vs width 2,048 2.2635 +/- 0.0036 / 2.0935 +/- 0.0096. Width 2,048 beats width 1,024 on every seed: paired val deltas -0.0608 / -0.0564 / -0.0520, test -0.0609 / -0.0467 / -0.0527. Width remains a real lever at the matched stable lr.
Width 4,096 at 5k lr 5e-4 seed 0 (`results/stepLM_enwik8_20m_w4096_in2_5k_lr0005_s0.json`, 39,455,436 params): val 2.2579 / test 2.0793 bpc vs width 2,048 seed 0 2.2595 / 2.0858 (deltas -0.0016 / -0.0065) at 2.54x parameters and 5,070 s wall. Width beyond 2,048 is essentially saturated at 5k; the extra recurrence width buys almost no bpc.
Full 100MB enwik8 corpus, w1024 inner2 5k lr 5e-4 seed 0 (`results/stepLM_enwik8_100m_w1024_in2_5k_lr0005_s0.json`; 100MB text decoded to 99,621,832 chars / 6,064 unique chars, 13,481,904 params): val 2.2320 / test 2.1996 bpc, wall 2,602 s. Its vocabulary (6,064) and test split differ from the 20MB corpus (vocab 2,764; w1024 5k lr5e-4 3-seed val 2.3199 / test 2.1469), so cross-corpus bpc is confounded; this is a first 100MB run, not a matched-corpus comparison.
Same-20MB-corpus Transformer baseline (`results/tf_d768_L2_ff2048_ctx64_5k_s0.json`, d768/L2/ff2048/ctx64, 15,326,924 params, AdamW lr 3e-4, 5k steps, seed 0): val 2.2831 / test 2.1156 bpc, wall 617 s. Step-LM w2048 5k lr 5e-4 seed 0 (15,534,796 params) has val 2.2595 / test 2.0858 (slightly better by -0.0236 / -0.0298) but wall 1,037 s (slower on this single GPU implementation run). One seed, untuned Transformer lr, different optimizer; not equal-quality efficiency evidence and does not support the >=3x speed target.
Same Transformer baseline at 20k steps (`results/tf_d768_L2_ff2048_ctx64_20k_s0.json`, same config/lr/seed): val **2.0728** / test **1.8933** bpc, wall 1,788 s. Step-LM w2048 20k lr5e-4 3-seed: val 2.1942 +/- .0025 / test 2.0127 +/- .0021, walls 4,610/5,212/5,501 s. At matched parameter count (~15.3-15.5M) and 20k steps, the Transformer is better by ~0.12 bpc and faster in wall time (shared-GPU contention caveat on step-LM walls); step-LM efficiency/superiority is not supported in this comparison (1 seed TF, untuned lr, different optimizer).
Smaller Transformer d384/L2/ff1024/ctx64 at 20k steps (`results/tf_d384_L2_ff1024_ctx64_20k_s0.json`, **4,912,332 params**, **3,912,192 MAC/token**, AdamW lr3e-4, seed 0): val **2.1693** / test **1.9954** bpc, wall **680 s** (`equal_quality_accounting.py`, `results/equal_quality_d384_vs_steplm.json`). It beats step-LM w2048 20k (val 2.1942 / test 2.0127) with **3.16x fewer params, 3.59x fewer MAC/token and ~7.5x shorter wall time** (shared-GPU contention caveat). Equal-quality step-LM/Transformer ratios are therefore >=3.16x params and >=3.59x MAC (worse), not <=0.1x, and step-LM is not >=3x faster: **all final targets fail in this comparison** (TF lr untuned). TF d384 20k 3-seed aggregate (`tf_d384_L2_ff1024_ctx64_20k_3seed_aggregate.json`): val **2.1662 +/- 0.0086** / test **1.9873 +/- 0.0097**, walls 680/365/366s (mean 470.5s). It beats step-LM w2048 20k lr5e-4 (2.1942/2.0127) by .0280/.0254 with 3.16x fewer params and 3.59x fewer MAC/token, and mean wall ~10.9x shorter. Step-LM 40k (2.1649/1.9827) is only slightly better than the TF d384 3-seed mean (-.0013/-.0046) while using 3.16x params, 3.59x MAC/token and 24.4x longer wall (11,487s vs 470.5s): still no efficiency speed/param/MAC target met.
Preliminary forward-latency benchmark (`inference_speed_bench.py`, `results/inference_speed_bench.json`; random initial weights, CPU single-thread, batch1 seq64, 5 iters, not equal-quality): step-LM w2048 0.378 s/batch (5.90 ms/token) vs TF d768/L2 0.0576 s/batch (0.90 ms/token); TF is 6.56x faster than step-LM in this random-weight CPU setup. This directionally contradicts a >=3x speed advantage; trained/GPU equal-quality latency is still unmeasured.
Accounting (`step_lm_accounting.py`, `results/step_lm_accounting.json`): with the 20MB enwik8 vocabulary of 2,764 decoded characters, the step-loop w2048 model's 15,534,796 parameters are embedding 5,660,672 + W 4,194,304 + c 16,384 + head 5,663,436; per-token matmul MACs are 14,049,280 (2 inner steps of w^2 plus one w*vocab head) and persistent state is 2,048 floats (8 KiB fp32 / 16 KiB fp64) with no KV cache. w1024 matches 6,720,204 likewise, and w4096 predicts 39,455,436 params / 44,875,776 matmul MAC per token. Most parameters at w2048 sit in the learnable embedding/head, not in the shared recurrence W (27% of params) - a concrete parameter-efficiency target (e.g., weight tying / smaller output coding) for the derived series. New local corpus: full 100MB enwik8 downloaded to `data/enwik8_100m.txt` (gitignored); runs pending. Weight tying (`arc_step_lm_v1.py --tie`) reduces the w2048 parameter count from 15,534,796 to 9,874,124 (head weight 5,660,672 shared with the embedding). Result at w2048 inner2 5k lr 5e-4 seed 0 (`results/stepLM_enwik8_20m_w2048_in2_5k_lr0005_tie_s0.json`, tie=true, params 9,874,124): val **2.9089** / test **2.7737** bpc vs untied seed-0 2.2595 / 2.0858 - simple weight tying at this lr/budget degrades severely (+0.649 / +0.688 bpc) despite -36.4% parameters. Preserved as a negative parameter-efficiency result (one seed, 5k updates; longer training/lr tuning untested).
Parameter-matched Transformer accounting (`inference_accounting.py`, `results/inference_accounting.json`): a d768/L2/ff2048/ctx64 causal Transformer has 15,326,924 params and 13,329,408 matmul MAC/token at context 64 (KV cache 3,072 floats/token, 196,608 floats at ctx64), vs step-LM w2048 15,534,796 params / 14,049,280 MAC per token and 2,048 persistent floats (no KV). Ratios step-LM/Transformer: params 1.014, MAC/token 1.054, state-at-ctx64 0.0104. This confirms the stated final targets (params<=1/10, MAC<=1/10 vs equal-quality Transformer) are **not met** by the current parameter-matched comparison; no equal-quality Transformer bpc is claimed yet.
## Limits

Character-level tiny Shakespeare only; a single sequence formulation
(token input added to the carried state each step - an application-level
choice, since the fixed-length ARC kernel has no notion of a token stream);
no adaptive spline coefficients `c` in the LM core (GELU activation only);
no learned positional encoding in the ARC student (the recurrence is the
only source of order); 2,000-step-scale training; single GPU; no claim of
state-of-the-art quality, scaling law, or of matching Transformers in
general. The teacher is a small 2-layer Transformer, not a large model.
