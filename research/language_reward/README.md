# ARC language reward and sensitivity study — 2026-12-15

## Scope
The exact fixed ARC core from the preceding TinyStories pilot is unchanged. All ARC inference consists of one-shot initial prompt encoding, eight synchronous recurrent updates of the same dense matrix W, and eight contiguous scalar differential readings (indices 12,13). No output/token feedback, teacher forcing, new trainable embedding, learned readout or attention is introduced. The previous teacher-generated data are reused unchanged (768 train, 96 validation, 160 test; 8 synthetic prompt-template families, 248 training output tokens; unseen test token IDs count as errors). The checkpoint's own language-model training data and independent prompt families are not evaluated. The teacher checkpoint is not included. All new networks are trained for 2000 accepted updates, batch32, Adam lr=.001, clip1, FP32, paired orthogonal initialization, 4 CPU workers, one BLAS thread per worker. Hardware AMD EPYC 9V74, effective clock unmeasured; Python3.13.5, NumPy2.3.5, SciPy1.17.0, OpenBLAS0.3.30. Same update budget within a width, not exactly matched total compute; selection diagnostics add small extra costs (sensitivity balancing adds 32 JVPs per model). Timing is not a controlled benchmark.

## Reward design
The previous frequency-width codebook is kept fixed in all conditions except the separately marked `ordered` coding control. A decoded class k occupies the interval [a_k,b_k); end bins extend to infinity. For the Cauchy perturbation with scale sigma, define p_k(o)=F((b_k-o)/sigma)-F((a_k-o)/sigma), F(z)=1/2+atan(z)/pi. Its derivative with respect to o is [1/(1+((a_k-o)/sigma)^2)-1/(1+((b_k-o)/sigma)^2)]/(pi sigma), with the infinite endpoint's term zero. This is the correct-class probability under a random scalar perturbation, not the teacher model's softmax distribution. The `mass` loss is -log(p_k)+4(1-p_k). The `prob` loss is 1-p_k. `cauchy` uses -log(p_k), `logistic` replaces Cauchy with logistic CDF, `interval` uses the prior Cauchy residual penalty outside the interior 70% of the correct finite interval. Scale decays .25 to .006 over training unless explicitly indicated. All eight ordered output positions participate in the loss. The code evaluates the Cauchy difference via atan2 to reduce cancellation. Numerical probability floor 1e-15 is unused at the ordinary scale/output ranges.

For sensitivity balancing, estimate each output time's weight-Jacobian RMS using two Rademacher directions every 128 updates (inverse square root of sensitivity, clipped .5–2 and normalized to mean1). This is a heuristic reward coefficient, not a proof of optimum or modified weight update. `seq` weights samples according to their current mean sequence loss (not exact product probability of full correct sequence); `hardpos` emphasizes high-loss positions. Both weights are treated as fixed within the update, not differentiated. All modes use the same core Adam implementation.

## Stage A/B: fixed codebook, 42 runs (seeds401–403)
Test token agreement medians (percent):
| reward/policy | N56 | N128 |
|---|---:|---:|
| interval / uniform |16.25|15.9375|
| logistic / uniform |7.96875|9.0625|
| cauchy / uniform |15.78125|16.71875|
| mass / uniform |16.875|16.015625|
| mass / sens |17.890625|16.484375|
| mass / seq |16.40625|14.6875|
| mass / hardpos |17.5|17.1875|
Mass was chosen for B on pooled median validation token agreement (19.5964% over six runs); no test-based selection. No exact agreement of eight teacher tokens. At N128 mass/uniform final weight sensitivity (estimated RMS across32 fixed training examples and4 Rademacher weight directions) per step medians: 3.144,2.963,3.940,3.246,3.881,5.720,6.331,5.981. Median 46.43% of 28 off-diagonal loss gradient cosine comparisons negative in final probe. This is not evidence of causal harm. Exact input-coordinate derivative RMS over32 validation examples, 13 input coordinates, medians .4486,.5414,.4305,.3723,.5382,.6259,.6198,.4937. Neither estimated weight nor input sensitivity simply vanishes at later times. The aggregate mass probe gradient norm on the three seeds (before clipping) has median 2.165 at initialization and 27.570 at completion, but sigma and weights change simultaneously. No full gradient clipping frequency recorded. Final output perturbation by +/- .001 changes at least one side's decoded class for a median 20.94% of output positions; median distance to nearest boundary .004831. This is a diagnostic perturbation of readout only, not measured floating point error. Minimum width of decoder interval .001405; training target-weighted median width .023085.

## Stage C: schedule and external code ordering (24 runs, seeds404–406)
Test token agreement medians (%):
| policy | N56 | N128 |
|---|---:|---:|
| original mass |18.59375|18.75|
| fast anneal (.0015 at step1000) |14.6875|14.375|
| switch to direct correct probability at step1000 |18.59375|19.0625|
| ordered codebook |16.5625|16.09375|
The coding control arranges codes using a one-dimensional weighted PCA of train-only template/position histograms; template ID never enters inference. This is an external coding change, not a reward-only comparison. The faster schedule worsens performance. The direct-probability switch does not give a robust improvement (and validation medians are lower than original mass for both widths). All 66 A–C trials have zero full teacher-sequence accuracy. Original-teacher maximum token accuracy across A–C is 20.078125%; this is a post-hoc maximum, not a selected independent result. Per-position mode baseline 19.6875%, template-conditioned mode with template identity provided externally 39.296875%.

`alignment.csv`: finite grid of 9 interior points per bin plus two outer endpoints; optimize scalar output separately for each training template and output position (64 independent slots, NOT the ARC). Train modal accuracy 42.9850%. At sigma .006, mass reaches 42.7246%, logistic 22.0703%; direct probability with sigma .00025 reaches 42.9850%. This indicates the narrowed mass objective is reasonably aligned with conditional modal accuracy when scalar output is independently adjustable. It does not establish that shared W can learn those outputs. Grid minimum is not an exact continuous optimization certificate.

## Stage D: simplified rewards to diagnose learning (18 runs, seeds404–406)
Derive global and template-conditioned modal sequences using training labels only. Template group is used ONLY for reward construction, not ARC input/inference. `global_mode` and `template_mode` train on the corresponding deterministic targets; `template_curriculum` uses template modal targets for the first1000 updates, then exact original targets. Results are separate diagnostic tasks, not full-language equivalence.
| width | policy | original teacher token agreement (%) | own diagnostic token agreement (%) | own diagnostic exact sequence agreement (%) |
|---:|---|---:|---:|---:|
|56|global_mode|19.6875|99.453125|98.75|
|128|global_mode|19.6875|99.84375|99.375|
|56|template_mode|21.09375|54.609375|1.25|
|128|template_mode|21.875|49.765625|0|
|56|template_curriculum|17.96875|—|—|
|128|template_curriculum|16.71875|—|—|
Original teacher sequence exact accuracy is zero in all84 runs, including D. The global diagnostic demonstrates generation of the eight contiguous scalar-coded tokens, but is input-independent. The conditional modal diagnostic is not learned reliably and the simple curriculum does not improve the true target. Stronger test of input dependence, different prompt families, and independent replication are required. The fixed codebook and tiny synthetic data remain limiting factors. Do not infer failure of architecture expressivity or generic language processing.

## Verification and reproducibility
`verify.py` independently recomputes FP32 forward outputs for all84 models, all1024 input rows/model: 86016 input-model pairs (13440 test). Scalar output max discrepancy0, decoded mismatch0, metric mismatch0; exact split input overlap0. Scalar loss finite-difference maximum absolute discrepancy2.1255e-8, directional BPTT2.9905e-10, directional JVP4.8852e-11. Core byte equality with preceding pilot verified. Original archive extraction was used only for provenance, not included in this bundle. Initial streaming launch unsupported, synchronous batches used. All data splits reused from prior pilot; successive phases are exploratory and are not independent of data and earlier findings. No independent training replay or teacher parity check in this study. Fixed curriculum and schedule choices in PLAN files are exploratory. Numeric sensitivity is not a certified error bound.

Run in a fresh extracted directory: install requirements.txt, then `python experiment.py A` repeatedly (at most8 unfinished runs per call), `python experiment.py B mass` repeatedly, `python reward_alignment.py`, `python experiment.py C`, `python experiment.py D` repeatedly, and `python verify.py`. Set JOB_LIMIT to a different number if desired. Existing model files are skipped. `verify.py` checks the core against the previously verified SHA-256 digest. All training targets included, no teacher checkpoint needed. Results include summary.csv, runs.csv, sensitivity.csv, input_sensitivity.csv, alignment.csv, checks.json, verification.csv and every saved model.

## Next hypothesis
The principal observable bottleneck is learning a conditional ordered output trajectory rather than simply emitting a sequence. Test input-conditioned reward gradients using paired contrastive inputs whose correct tokens differ, and compare a teacher-soft-distribution categorical objective with the hard greedy targets. Keep inference unchanged. Use template-disjoint data and train-only model selection; compare with global, conditional-frequency and simple input-based baselines. No costly time reassignment or architecture additions are required for this sequence task.
