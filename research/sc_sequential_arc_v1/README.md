# Sequential context formation: current-main inventory and SC-AB02 correctness

This directory starts the P0 sequential-context extension
(`research/analytical_study/SEQUENTIAL_CONTEXT_RESEARCH.md`) without modifying
Original ARC. It is separate from the queued AB-01..AB-17 ablations.

## SC-00 inventory

See `research/analytical_study/SC00_INVENTORY.md` (audited commit
`7807a8c58f9f5f5f9448be89137221525f3eb74d`). Summary:

- Current pure Original ARC language/TinyStories pipelines (`arc_language_scale_v1`,
  `arc_tinystories_prefix128_v1`, `arc_lang_compliant_v15`, `arc_sequence_scale_v1`,
  `arc_seq_longer_v1`) **pack the full context/sequence into one one-shot initial
  vector** and never carry a token-by-token state.
- Current derived sequential models in `research/arc_lm/` (`arc_lm_v1/v2`,
  `arc_step_lm_v1/v2`, and step-LM derivatives) already carry state token by
  token, but they are explicitly derived (learnable embeddings/heads, GELU or A2
  learned spline corrections) and lack a fixed Original-ARC `phi(W h + B x)` /
  prefix-cache continuation API. They reset state per sequence and must not be
  cited as Original ARC sequential evidence.
- New pure fixed-W/B sequential interface tests are therefore not duplicates;
  next steps are SC-AB01/03/04/05/06/07/08/09 under matched budgets.

## SC-AB02 prefix split equivalence correctness control

Script: `verify_sc_ab02.py`; receipt: `sc_ab02_prefix_split_equivalence.json`.

Fixed deterministic interface (derived sequential-interface candidate, **not**
Original ARC one-shot semantics):

- width N=20, token vocab V=7 (tokens 0..6), fixed W/B/h0=0, fixed analysis
  projection R (7×20); no dropout, no learned modules, no RNG use in forward.
- Primary transition `G_x(h) = phi(h W^T + x B^T)` (`preact`) and pre-state
  injection control `phi((h + x B^T) W^T)` (`prestate`).
- 120 deterministic sequences length1..8 including explicit `[1,2,3,4,5,6]`,
  repeated-token `[0,0,0,0]`/`[2,2,3,3,4,4]`/`[1,2,1,2,1,2]`; **661 split
  comparisons** per transition (all split points incl empty/full).
- Separate state/output trajectories, serialization roundtrip, batch
  independence, NumPy vs PyTorch exact phi backend, and FP32/FP64 tolerance checks.

Predeclared tolerances: FP64 absolute ≤`1e-12`, FP32 absolute ≤`1e-4`.

| transition | split comparisons | FP64 state max | FP64 output max | serialization | batch indep. | NumPy–Torch FP64 | FP32 state max | FP32 output max | PASS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| preact `phi(hW^T+xB^T)` | 661 | 0.0 | 0.0 | 0.0 | 0.0 | 1.67e-16 | 9.93e-8 | 5.86e-8 | yes |
| prestate `phi((h+xB^T)W^T)` | 661 | 0.0 | 0.0 | 0.0 | 0.0 | 1.39e-16 | 7.11e-8 | 4.19e-8 | yes |

Both empty-prefix and full-prefix max diffs are 0.0. Result: **SC_AB02 PASS**
(state and logits/readout projections match under carried prefix split at every
split point including the explicit `[1,2,3,4]+[5,6]` test); no target leakage or
dropout path exists in this interface. This is a correctness control, not an
accuracy comparison.
