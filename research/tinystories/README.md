# ARC / TinyStories 1M checkpoint imitation pilot (2026-12-14)

## Objective and scope
Use the supplied `1M.zip` as a fixed teacher to examine whether an unchanged ARC network can learn an ordered, contiguous English continuation from an entire initial prompt. This is not standard next-token prediction: ARC emits a fixed-length output sequence from a single initial state, without input or output reinjection. The original checkpoint's name is not its actual total parameter count. Its GPT-Neo configuration is 8 layers, width64, 16 heads, vocabulary50257, position capacity2048. Stored nonbuffer weight elements: 3,745,984; token embedding 3,216,448, position embedding 131,072, remaining 398,464. Output projection assumed tied to token embedding (no separate head tensor). The teacher README names TinyStories (arXiv:2305.07759). The supplied teacher weights are not redistributed in this bundle.

## Teacher and data
`teacher.py` uses tensor-only `torch.load(weights_only=True)` on the supplied ZIP, and implements the GPT-Neo computation directly from the checkpoint, including its saved attention masks, unscaled attention logits, tanh GELU, layer normalization and tied embedding output. Standalone byte-level BPE uses the original vocabulary and merge rules. Hugging Face Transformers was unavailable; numerical equivalence to the official library was not independently verified. All 1,024 prompt strings round-trip exactly through this tokenizer. Teacher outputs for 16 test prompts reproduce exactly when generated individually rather than batched. Eight greedy BPE continuation tokens per prompt (EOS padded with EOS if necessary). Four EOS tokens occur in the dataset.

Eight hand-written prompt templates, 24 names, 16 nouns per template. Seed826425 chooses 128 distinct combinations per template: 96 training, 12 validation, 20 test. Total 768/96/160. Input length 6–13 tokens, zero exact overlap between splits. Test prompts have seen templates, names and input vocabulary; this is a small synthetic family, not an independently sampled TinyStories test corpus. No original TinyStories training corpus was supplied. Teacher targets span 248 distinct training token IDs and 161 distinct test IDs. Compact codebook excludes 1.640625% of test target tokens (counted as errors). All eight test positions are scored; no filtering to favorable targets. Teacher greedy is the imitation target, not necessarily the only valid English continuation.

## ARC conditions
Unchanged `arc/core.py`, byte-identical to the previous sequence pilot: bounded piecewise quadratic activation, fully connected shared W, synchronous updates, zero-based fixed differential readout (12,13), no teacher forcing/feedback, ordinary BPTT+Adam, no learned input embeddings or output heads. Fixed initial slots exclude readout coordinates, unused coordinates zero. Default input is a fixed modular permutation of full vocabulary IDs scaled to [-.75,.75], pad=.95. Alternate bit input maps the 141 training input symbols including pad to 8 fixed bipolar bits per slot (no unknown test input IDs). External codebooks/decoder metadata are not trainable parameters and are not counted as W; they still consume storage. Vocabulary/tokenizer resource is separate.

FP32 states and weights, batch32, Adam lr=.001, clip1, 1500 accepted updates per run, two initializations301/302, orthogonal W. 40 runs across 20 width/encoding/loss conditions. Equal update counts, not equal FLOPs: dense MAC cost grows with width squared and steps; hex/byte use more updates within one trajectory. All data, seeds, configurations, model weights and test output IDs included. No tuning on test outputs used to select a final model; this is an exploratory set of methods designed in successive stages. The best observed seed is descriptive, not independent model-selection evidence.

- `full`: 8 contiguous scalar codes spanning all 50,257 BPE IDs; MSE.
- `compact`: 8 uniformly spaced scalar codes over 248 training output IDs; MSE.
- `byte`: first 16 UTF-8 bytes of teacher's 8-token continuation, 0 pad if needed; 16 output steps; MSE; byte accuracy is not BPE token accuracy.
- `hex_full` / `hex_compact`: 4 / 2 fixed hexadecimal digits per token index, 32 / 16 output steps; MSE. Invalid reconstructed IDs are errors. Diagnostic encoding, not 1 BPE token per step.
- `cauchy_scalar` / `cauchy_bits`: compact codebook, scalar or fixed-bit input; mean log(1+(residual/sigma)^2), sigma decays exponentially from .25 to .006 across updates.
- `mse_bits`: same fixed-bit input, uniform compact MSE.
- `interval`: 248 fixed unequal decoding intervals over [-.75,.75], widths proportional to a mixture of 20% uniform and 80% empirical training target frequency; fixed external decoder. Reward residual equals distance to the interior 70% of the correct interval, Cauchy schedule as above. Train-only boundaries. Eight contiguous output steps. This changes the encoding/reward, not recurrence or readout.

## Results
See summary.csv and runs.csv. All 40 models have zero exact sequence match on the 160 test prompts (8 BPE tokens or 16 bytes depending on task). For 8-token tasks, global per-position modal baseline=19.6875% token agreement; template-conditioned per-position modal baseline (given the template identifier as an extra diagnostic input)=39.296875%, 1.25% full-sequence agreement. The global baseline requires no prompt input. For bytes the corresponding accuracies are 33.3203% and 48.8281%. These are simple empirical frequency controls, not comparable neural language models.

| Method | W parameters | Median symbol or token agreement |
|---|---:|---:|
| Full vocab MSE |784 / 3136 / 16384|0 / .078125% / .0390625%|
| Compact MSE |784 / 3136 / 16384 / 65536|.625% / 1.05469% / 1.17188% / .97656%|
| Byte MSE |784 / 3136 / 16384|2.14844% / 1.93359% / 2.38281% (bytes)|
| Compact hex MSE |3136 / 16384|3.71094% / 4.45313%|
| Compact Cauchy |16384 / 65536|4.88281% / 4.49219%|
| Compact interval Cauchy |16384 / 65536|14.96094% / 13.4375%|

Best individual agreement=15.3125% (interval, width128, seed302). Below both token baselines; increasing width to256 does not improve this experiment. No model successfully replaces the teacher. Small data, limited update budget, arbitrary scalar codes, fixed output length, and teacher imitation objective all limit interpretation. Failure does not prove lack of architectural expressivity, nor identify a unique cause. Output coding is an important separate confound. Mean squared error over arbitrary token IDs can favor an intermediate code rather than the most frequent categorical target.

`teacher_scoring.json` evaluates teacher conditional NLL of selected generated 8-token sequences on the same 160 prompts. Teacher greedy NLL1.035 nats/token; global mode7.359; template mode3.583; interval128 9.725–9.728; interval256 9.650–10.086. These scores measure teacher preference on generated sequences, NOT conventional held-out human text perplexity. Actual generated samples are included. No natural-language fluency or compressed teacher equivalence demonstrated.

## Reproduction
Python3.13.5, NumPy2.3.5, torch2.10.0+cpu, regex2026.5.9, threadpoolctl3.6.0; AMD EPYC9V74, four-CPU container quota, four workers, one OpenBLAS0.3.30 thread per ARC process, teacher two torch threads; effective clock unmeasured. No speed benchmark against teacher. In fresh extracted directory, place `1M.zip` one directory above if reproducing teacher generation/scoring. `python teacher.py` regenerates targets (included data can be used without teacher), `python run.py`, `python digits.py`, `python robust.py`, `python interval.py`, `python verify.py`, `python fluency.py`. Remove models folder for a fresh training replay (`run.py` skips existing entries). Only the user-supplied archive is needed externally. The teacher's generated targets are included; the teacher checkpoint is not.

## Checks
40/40 models independently replayed at FP32 on all160 test inputs (6,400 input-model pairs); max output discrepancy0, decoded mismatch0. FP64 recomputation on same saved FP32 weights: max scalar output discrepancy3.7341e-6, 6 decoded symbol mismatches due to changed numerical precision. Directional finite-difference errors on Cauchy and interval gradients3.2241e-11 and2.9811e-11. All test prompts disjoint from training and validation. Initial streaming command unsupported; synchronous launch completed. A boolean-index bug in verification was fixed before rerunning all checks; training unchanged. No independent full training replay or official Transformers parity claim.

Next: a controlled categorical reward/coding study with more teacher-generated sequences, independent template families and a stronger non-autoregressive baseline; only then increase P, input length and output length. Preserve core architecture and explicitly report any external encoding changes. No claim of TinyStories-level generative capability.
