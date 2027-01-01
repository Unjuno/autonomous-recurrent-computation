# Roadmap — 2026-12-15

## Frozen architecture and research objective

Preserve one-shot input, one dense asymmetric shared matrix with self-connections, synchronous updates, the bounded piecewise-quadratic activation, and the fixed two-coordinate scalar differential readout. No internal attention, gates, routers, prescribed modules, hidden targets, or token reinjection. Optimize external reward provision and training; diagnostic interventions do not change the inference architecture. The number and placement of input coordinates, width, horizon, and output-reward schedule are explicitly reported.

The objective is to acquire useful calculations with minimal **quality-matched inference cost**, while measuring the full training cost needed to discover them. Smaller stored weights alone do not imply faster inference.

## R1 — Analytic witnesses and acquisition difficulty (highest priority)

Use exactly realizable target families, not only random teacher networks. Compare target shape, number of outputs, peak amplitude, input distribution, and known minimal internal depth independently. The pure-power family has an exact minimal horizon; its witnessed six-edge construction is not a minimum-edge theorem. Do not identify degree with difficulty. Record censored time-to-quality and retained quality after crossing the threshold.

Cross width, input dimension, and horizon on the same analytic families. Include exact zero-padding of smaller teachers as a representability control. Report same-update and same-training-MAC comparisons separately. A reduction in updates is not necessarily a reduction in total compute.

## R2 — Reward provision

Retain fixed known times and inexpensive reassignment as baselines. Compare terminal rewards, ordered contiguous outputs, backward curriculum, target-conditioned reconstruction where appropriate, and whole-sequence value rewards. No hidden-state prescription. Distinguish information given at training and inference. Track attempted updates, probe and selection cost, and evaluation on new data. Expensive candidate selection must justify its cost against simpler alternatives. Earlier reverse curricula, expensive optimizers, and sensitivity corrections have not established a universal advantage.

## R3 — Functional composition and reuse

Test acquisition of multiple related analytic functions, including held-out combinations and genuinely useful reused subcomputations. Compare with unrelated task controls and independent/direct predictors. Measure causal contribution of internal state and shared weights by diagnostic interventions, not by forced clustering, masking during training, or hand-built modules. Path counts are not independent parameters; first-order rank and nullspace size are not observed functional reuse. Compare sequential and joint learning under matched budgets and track preservation of old functions. Determine whether useful function count and sharing efficiency actually improve with scale.

### Weight statistics and invariance across recurrent steps (2027-01-01)

In a [controlled 16-input study](../research/weight_abstraction/README.md),
neither weight entropy nor signed row cosine reliably predicted permutation
stability. Equalizing absolute weights increased two errors on variance
prediction. Retain these statistics as diagnostics. Pair them with input
gradients, target-preserving transformations and pairs that share a mean but
require different answers.

For PS-ARC, compare removing a known nuisance component during ingestion,
during autonomous updates, during both or during neither. A common offset can
be irrelevant to the raw task and still carry a useful intermediate result
after a nonlinear step. Include tasks where the offset determines the answer,
and check with held-out shifts and matched state perturbations. Keep the
Original ARC reference unchanged. The [construction](../research/weight_abstraction/THEORY.md)
and small synthetic experiments do not establish a language-model gain.

## R4 — Input-information and long-output scaling

Vary the number of independent raw input coordinates, width, output count, and preparation horizon independently. Measure finite-precision state retention, ability to preserve earlier outputs, per-output error, and full-series accuracy. Fixed-state compression and reliable target-free readout timing/termination remain open. Do not confuse an increased number of outputs with a longer horizon, or a longer trajectory with a requirement for deeper calculation.

## R5 — Language and equal-quality efficiency

First establish fit on small language tasks and generalization to held-out compositions. Measure natural valid alternatives, context consistency and sequence quality separately from exact token agreement; avoid using the same teacher-generated targets as the only measure of quality. The current scalar coding and fixed synthetic tasks do not demonstrate broad language ability. Include simple frequency/nearest-neighbor controls and direct multi-output MLPs. Compare conventional recurrent/state-space and Transformer baselines with comparable quality, input information, precision and hardware. Include all encoding, decoding, memory and latency costs. Compare amortized output throughput and initial latency separately, not only an intentionally restarted ARC baseline.

## Decision protocol

Before each confirmation, fix the target functions, seed/data split protocol, quality threshold, primary metric, compute budget and stop rule. Use exploratory seeds only for design selection; confirm on independent seeds and data. Report failed/unfinished jobs, range and uncertainty, and distinguish exact arithmetic proofs from finite precision and empirical convergence. Record whether the reported number counts independent jobs, extensions, or checkpoints. No claim of universal scaling or superiority is made until controlled evidence supports it.

Current evidence and limitations: [research index](../research/README.md), [analytic difficulty](../research/analytic_difficulty/README.md), [width learning](../research/width_learning/README.md), [scaling theory](../theory/scaling.md).
