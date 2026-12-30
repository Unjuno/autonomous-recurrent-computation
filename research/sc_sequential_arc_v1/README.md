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

## SC-AB01/03/06/09 sequential-ARC pilot (5 paired seeds, shared regression task)

Script `run_sc_pilot.py`; receipts `sc_pilot_main_runs.csv`,
`sc_pilot_main_summary.json`, `sc_ab09_causal_main_runs.json`,
`sc_ab09_causal_main_summary.json`; verifier `verify_sc_pilot.py` (10/10 PASS).
Derived sequential interface only (Original ARC one-shot core untouched):
fixed W (width64 unless noted), fixed phi, fixed differential readout, tokens
u,v,w injected at steps0,1,2 then autonomous steps3..15, readouts at times
[7,11,15], train2048/val512/test2048 paired seeds0..4, batch128, 800 AdamW
cosine updates lr3e-3->3e-4 wd0.01 clip1.0 FP32 RTX3080. Packed one-shot gets
the concatenated (u,v,w) in coords0..2 at step0 and takes the same 16 W updates
and same readouts. Pass criterion max per-target normalized MSE <=0.01.

| variant | test max NMSE mean | pass/5 | params | MAC/example | result |
|---|---:|---:|---:|---:|---|
| packed one-shot (prefix baseline) | **0.000159** | 5 | 4,096 | 65,536 | strongest |
| seq fixed B preact full BPTT | 0.002973 | 5 | 4,096 | 65,728 | 18.7x packed error |
| seq learned B preact full BPTT | 0.001131 | 5 | 4,160 | 65,728 | better than fixed preact, still7.1x packed |
| seq fixed B prestate full BPTT | 0.000340 | 5 | 4,096 | 65,728 | **8.7x lower than fixed preact** |
| seq learned B prestate full BPTT | **0.000329** | 5 | 4,160 | 65,728 | best seq; only3/5 wins vs fixed prestate |
| seq learned B preact width63 | 0.000853 | 5 | 4,032 | 63,693 | beats learned64 4/5 with lower params/MAC;5.4x packed |
| seq fixed preact TBPTT8 | 0.020817 | 1 | 4,096 | 65,728 | truncated gradient hurts |
| seq fixed preact TBPTT4 | 0.019415 | 2 | 4,096 | 65,728 | truncated gradient hurts |
| seq fixed preact TBPTT2 | 0.251478 | 0 | 4,096 | 65,728 | nearly fails |
| seq fixed preact reset tokens | 1.160619 | 0 | 4,096 | 65,728 | state carry across tokens essential |
| seq fixed preact terminal-only loss | 2.286689 | 0 | 4,096 | 65,728 | intermediate targets essential |

- **SC-AB01**: packed one-shot beats every sequential variant 5/5 on paired seeds;
  sequential fixed preact still passes5/5 but is18.7x worse, so sequential
  formation does not improve this task at matched budget. Carry vs replay exact
  equivalence holds (max diff0 across all seq runs) as a correctness control.
- **SC-AB03**: pre-state injection `phi(W(h+Bx))` dominates preactivation
  injection `phi(Wh+Bx)` 5/5 with 8.7x lower fixed-B error and3.4x lower
  learned-B error. Learned B vs fixed prestate is only3/5 wins/tiny3% mean
  improvement at+64 params. Width63 learned-preact beats width64 learned-preact
  4/5 with slightly lower params/MAC but is still5.4x worse than packed.
- **SC-AB06**: full BPTT wins5/5 over TBPTT8/4/2; TBPTT8 pass1/5 (7x error),
  TBPTT4 pass2/5 (6.5x), TBPTT2 pass0/5 (84.6x). Resetting tokens fails0/5
  (test1.161, ~390x full BPTT) and terminal-only loss fails0/5 (2.287, ~769x);
  forward carry and gradient carry both matter in this short-horizon pilot.
- **SC-AB09 causal state tests**: baseline0.002973. Zero carried state3.496
  (~1176x), shuffled state2.033 (~684x), norm-matched random state2.787 (~937x),
  earlier tokens zeroed3.524 (~1185x) -> carried state is causally used, not
  token-local. Perturbing along W's top singular direction (eps=0.1 mean state
  norm) raises NMSE to0.0695 (~23x) vs random-direction perturbation0.0114
  (~3.8x); direction delta ratio ~7.9x.
- **Horizontal not yet done**: SC-AB04, SC-AB05, SC-AB07 (language/enwik8),
  SC-AB08 (runtime/cache), SC-AB10. This pilot is one synthetic shared task and
  does not establish language superiority or frontier performance.
