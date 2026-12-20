# Audit: Original ARC invariants vs the ARC-LM work (2026-12-20)

Authority: user instruction "ARC研究のアーキテクチャ逸脱防止命令" (2026-12-20).
Scope: `research/arc_lm/` (ARC-LM v1/v2 and all derived runs) and the
classification of already-published ARC-AOS series.

## Original ARC invariants (governing)

- one dense recurrent coupling matrix
- the same weight matrix shared across all internal steps
- synchronous update of all elements
- one-shot input into the initial state
- the original activation function
- the original fixed scalar output
- no learnable input layer
- no learnable output layer
- no bias
- no attention
- no gates
- no router
- no external information injection into intermediate states

## Audit finding: ARC-LM v1 / v2 are DERIVED architectures, not Original ARC

The ARC-LM series keeps the dense W, synchronous updates and shared W, but
it violates the invariants below. Its results must therefore be cited as
derived-architecture research, never as Original ARC capability.

| ARC-LM component | Invariant violated | v1 | v2 |
|---|---|---|---|
| `nn.Embedding(vocab, width)` token embedding | no learnable input layer | yes | yes |
| token vector added to the carried state at every step | one-shot input; no intermediate-state injection | yes | yes |
| carried state across tokens (recurrent sequence loop) | one-shot input into the initial state | yes | yes |
| `nn.Linear(width, vocab)` decoder | no learnable output layer | yes | yes |
| GELU activation | the original activation function | yes | no (phi0 + learned c) |
| fixed scalar readout used only as `last_probe` | the original fixed scalar output (demoted to probe) | yes | yes |

Classification: `DERIVED_ARCHITECTURE` for every ARC-LM run
(`arc_lm/results/*.json`, including the width, lr, k-step, seq-length,
distillation, seed-replication and 200M-feasibility runs). Existing results
are preserved unchanged; they are only re-labelled by this audit and by the
banner in `research/arc_lm/README.md`.

## Approved extension series (independent from Original ARC)

- ARC-AOS studies (`research/adaptive_self_organization/`): approved
  extension series with its own preregistered protocol and ledger.
- Kernel regression / K1 kernel studies: approved extension series.
- Synchronization-parameter studies (H16/R18): approved extension series.
- ARC-AOS activation variants (phi/tanh/gelu tuning): an explicitly
  declared activation-tuning series, never Original ARC performance.

## Compliant language-processing directions (Original ARC only)

Use the Original ARC as-is - fixed input vector, dense W, shared W over
steps, synchronous updates, original activation, fixed scalar readout, no
learnable input/output layers:

1. Fixed input code: a token (or context window) is encoded into the input
   vector by a fixed, non-learnable code (e.g., one-hot or binary code).
2. Fixed scalar output as the language interface: read the fixed scalar
   output at several distinct active times; each scalar carries one bit of
   the next token's fixed binary code. Decoding is analysis-side (nearest
   code), not a learned layer.
3. Temporal computation: the recurrence over `steps` performs the
   computation; the multi-time readout provides the multi-symbol output.
4. Memory across tokens only through the input encoding (one-shot), not by
   carrying hidden state between examples.
5. Reward / learning-principle studies on top: what W, c (and any approved
   A2 coefficients) learn from the bit-code objective.

## Continuation

The first compliant experiment is `arc_lang_compliant_v1.py`: one-hot token
input, 7-bit fixed code of the next token as the target of the 7-time fixed
scalar readout, trained W and c only (frozen `model_kernel_v1`), with a
context-2 variant (fixed concatenated one-hot input). No learnable input or
output layer, no attention, no gates, no sequential injection.
