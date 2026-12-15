# ARC conditional reward, teacher distribution and fitting diagnostic — 2026-12-15

## Scope and provenance
The ARC core is byte-identical to the preceding language reward archive (core SHA-256 recorded in checks.json). Same fixed two-coordinate differential scalar readout, same one-shot hashed scalar prompt token encoding, same dense shared W, same 8 contiguous updates, no recurrent input injection, learned head, additional trainable module or teacher forcing on the ARC side. Teacher labels are from the previously saved 1024 distinct artificial English prompts. The supplied 1M.zip is required only to regenerate the soft targets, and is NOT redistributed here. The standalone teacher implementation from the TinyStories pilot reproduces all 8192 previous greedy target tokens; equivalence to the official Transformers implementation remains unverified. In soft_targets.py, distributions are evaluated on the stored greedy prefixes (including any stored EOS suffix), not sampled marginal distributions. Only the top eight tokens within the training vocabulary are used, renormalized. This is a deliberately lossy teacher approximation. Mean retained original teacher mass on training positions is 0.731832 (A) and 0.747324 (B); all training-vocabulary mass is 0.771247 and 0.784302. No teacher logits or labels enter ARC inference. Teacher argmax matches saved Y exactly. Stage B holds out prompt families from this same corpus, not a new independent corpus. Earlier results influenced the design; these are exploratory tests.

## Experiment
84 completed models, FP32, Adam lr=.001, 2000 accepted updates, batch32, clip1 except stage C clip10/no clip, orthogonal initialization paired by width, seed, stage. Each batch contains 16 random train anchors and 16 partners randomly chosen from nearest Hamming-distance train examples in the same template with at least one differing teacher token. All policies in a paired cell share batches. Template metadata is used for sampling, never given to ARC. Cauchy scale .25 to .006 exponentially. All losses supervise eight consecutive outputs; no time reassignment. Test decode uses fixed boundaries and no target information. Original split: 768/96/160 (train/valid/test); original codebook 248 train tokens (1.640625% test OOV). Stage B: groups 0–5 train, 6 valid, 7 test, 768/128/128, 237 train tokens, 8.7890625% test OOV. Fit stage D retains original codebook, derived from all original train labels, and uses nested subsets of train prompts. This is not a pure small-data training protocol, only a fitting diagnostic.

For output o and class k, p_k(o) is the Cauchy perturbation mass in its fixed bin, including infinite outer endpoints. Base loss -log p_k + 4(1-p_k). Pair loss adds mean log(1+exp(log p_wrong-log p_correct)) over differing target positions, evaluating both directions of each pair. It favors correct vs partner labels but does not directly optimize pair exact accuracy. Jitter loss averages base loss at o +/- .001. Soft CE is -sum_k q_k log p_k for renormalized top8 q; hybrid is half hard base plus half CE. Stage C balanced weights are 1/sqrt(1+training frequency of target at position), normalized by the sum in the minibatch. Clipping uses the same Adam implementation with differing thresholds; these are optimizer diagnostics, not pure reward-only comparisons. D uses ordinary mass. All trainable parameters are W, external codebook and teacher data not counted as W parameters.

## Results (median token agreement, percent)
Stage A (30 models, seeds511–513):
|Mode|N56|N128|
|---|---:|---:|
|mass|17.109375|17.5|
|pair|11.953125|13.046875|
|jitter|17.03125|18.4375|
|hybrid|17.5|17.265625|
|soft|14.140625|14.84375|
None passes the preregistered exploratory >=2 percentage point improvement at both widths and >=2/3 paired wins. Pair increases differing predictions on differing target slots at N56 from 67.24% to 81.03%, but both correct falls from .12315% to zero. Nearest-neighbor test pairs are directed and may overlap; not independent observations. Jitter at N128 reduces median readout perturbation flip fraction from 20.47% to 19.14%; small, inconsistent token gain. Perturbation is diagnostic, not physical rounding uncertainty.

Stage B (18 models, seeds514–516, template-disjoint):
|Mode|N56|N128|
|---|---:|---:|
|mass|1.26953125|.9765625|
|pair|1.66015625|1.07421875|
|hybrid|1.85546875|1.26953125|
Hybrid wins 3/3 pairs each width, but absolute gains <.6 pp. All remain below simple global-mode baseline 2.05078125%. This split changes the target distribution and lexical coverage; it does not isolate one factor.

Stage C (24 models, seeds517–519):
|Mode|N56|N128|
|---|---:|---:|
|mass|16.875|16.328125|
|clip10|17.265625|16.71875|
|noclip|15.9375|15.546875|
|balanced|10.46875|10.3125|
Median clip rate for mass is .989/.990, and for clip10 .3965/.370. No policy passes gate. Inverse-frequency weighting is not evaluated for rare-class utility separately, so failure refers to the specified overall token accuracy objective only.

Stage D (12 models, seeds520–521, fitting subset):
|Subset prompts|N56 fit token accuracy %|N128 fit token accuracy %|
|---:|---:|---:|
|16|50.390625|37.890625|
|64|33.7890625|31.25|
|256|21.8505859375|18.896484375|
Zero exact fit sequences in all D runs, despite repeated training exposures. Zero exact original test sequences in all 84 runs. Finite update budget, not a proof of representational impossibility; no global optimization claim.

## Simple baselines and interpretation
Original split global per-position mode19.6875%, oracle template mode39.296875%, raw token Hamming nearest-neighbor46.25% and 16.25% exact sequences on test. The last baseline uses train prompts and targets as external memory; it has much higher storage than just W, so not a matched parameter comparison. It establishes usable input-conditioned structure in the current data. Hamming nearest neighbor uses raw token identity, not the scalar hash geometry. On unseen template group7, nearest neighbor2.34375% (0 exact). Distinguish memorization, input dependence, and generalization. Increasing output sensitivity alone did not help; the learning objective/representation/optimization bottleneck remains unresolved. Next test should first solve a two-prompt conditional sequence task, then increase examples and vocabulary, and explicitly compare simple scalar output reward landscapes and multiple initializations before additional large language sweeps. No evidence of language model replacement or causal functional reuse.

## Verification
verify.py independently reimplements forward, recomputes all 84 models on all1024 prompts each (86016 input-model pairs), exact FP32 output and decoded/metric match, 22 paired initialization groups match, no duplicate raw inputs; 50 directional scalar loss and 50 directional BPTT checks in FP64 across mass/pair/jitter/hybrid/soft, maximum abs errors 1.61e-9 and 1.14e-9. No independent training replay. Stage D subset metric verified. Balanced objective is not included in numerical gradient checks; its weighted derivative is directly computed with fixed weights. All A/B models used original conditional.py behavior; current script adds C/D diagnostics and fit fields without changing A/B update equations. Unsupported streaming launch was retried synchronously before scripts were created. Budget compares accepted updates, not exact operation or wall-clock cost (soft rewards require extra per-token math). CPU AMD EPYC 9V74, 4 workers, BLAS explicit one-thread limits; clock not measured. See requirements.txt, plans and checks.json.

## Reproduce
Extract bundle; pip install requirements.txt. Saved soft_targets.npz permits training without the teacher checkpoint. To regenerate it: python soft_targets.py /path/to/1M.zip. In a fresh directory without models, repeat `python conditional.py A` until 30 runs, B until 18, C until 24, D until 12; JOB_LIMIT controls batch size (default 8). `python verify.py` exports summary, runs, baseline, paired, verification and checks. Existing model JSONs are skipped. The exact teacher checkpoint must be supplied separately. No GitHub update performed during this stage.
