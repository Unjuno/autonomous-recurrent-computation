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

## SC-AB04 autonomous steps T and branch-vs-commit (`run_sc_ab04.py`)

Derived sequential prestate fixed-B width64 interface, tokens u,v,w at steps
0..2, target y=uv read after T autonomous F steps; 5 paired seeds, 800 updates
batch128, `verify_sc_ab04_ab08.py` PASS. T=0 reads immediately after w; T=1..8
adds autonomous compute. Same-W vs separate-W control at T=4 uses 2 matrices
(2x params, same transition MAC).

| variant | test NMSE mean | pass/5 | params / MAC | state drift ratio | next-input rel diff | next-input readout diff |
|---|---:|---:|---:|---:|---:|---:|
| T0 same W | 0.000443 | 5 | 4,096 / 12,480 | 0.0 | 0.0 | 0.0 |
| T1 same W | 0.000163 | 5 | 4,096 / 16,576 | 1.631 | 1.461 | 0.0784 |
| T2 same W | 0.000114 | 5 | 4,096 / 20,672 | 1.896 | 1.549 | 0.0723 |
| T4 same W | 8.8e-5 | 5 | 4,096 / 28,864 | 2.247 | 1.835 | 0.0626 |
| T8 same W | **4.6e-5** | 5 | 4,096 / 45,248 | 1.883 | 1.530 | 0.0505 |
| T4 separate W | **4.6e-5** | 5 | 8,192 / 28,864 | 1.688 | 1.493 | 0.0945 |

- More autonomous T monotonically lowers error T0>T1>T2>T4>T8 (T4 beats T0
  5/5, T8 beats T4 5/5); extra compute helps this task.
- Separate autonomous W at T=4 roughly halves error (4/5 paired wins vs tied
  T4) but doubles parameters; T8 tied matches its error at lower param budget.
- Branch vs commit: for T>=1, keeping prefix state for next token vs committing
  F^T(h) gives state drift ratio1.63-2.25, next-input relative state difference
  1.46-1.83, and readout difference0.05-0.08; branch/commit choice materially
  changes future-token behavior. T0 is exactly identical (0.0).

## SC-AB05 focused memory/order length/width pilot (`run_sc_ab05.py`, partial)

Derived fixed-B prestate sequential ARC, scalar tokens u~U[-0.4,0.4], 5 tasks,
train at L=8 + T=4 autonomous steps, evaluate seen L=8 and held-out L=4,16;
widths32/64, 5 paired seeds, 800 updates batch128; `verify_sc_ab05.py` 7/7 PASS.
Tasks: delayed_first (u0 across 7 distractors), last_token (recency control),
pos1 (early position/permutation), alternating_order (sum (-1)^t u_t/sqrt(L)),
mean_all (permutation-invariant control).

| task | w32 L8 | w64 L8 | w32 L16 | w64 L16 | pass L8 | pass L16 |
|---|---:|---:|---:|---:|---:|---:|
| delayed_first | 0.000235 | 3.9e-5 | 3.602 | 2.699 | 5/5 | 0/5 |
| last_token | 0.000197 | 4.3e-5 | 0.0218 | 0.0226 | 5/5 | 1/5 |
| pos1 | 0.000228 | 4.0e-5 | 3.265 | 2.177 | 5/5 | 0/5 |
| alternating_order | 0.000104 | 4.0e-5 | 0.497 | 0.157 | 5/5 | 0/5 |
| mean_all | 3.3e-5 | 1.1e-5 | 0.413 | 0.339 | 5/5 | 0/5 |

- At seen L=8 all tasks/widths pass5/5; width64 lowers mean L8 NMSE on every
  task (roughly4-5x).
- **Held-out length generalization fails broadly**: at L=16 only last_token
  passes1/5; all other tasks0/5. delayed_first jumps from3.9e-5 to2.699
  (~69,000x) at w64, pos1 to2.177, alternating to0.157 (w64) vs0.497 (w32,
  width helps ~3.2x but still fails). At L=4 recency last_token succeeds
  (1.9e-5), while delayed_first/pos1/mean_all fail(0.52-1.01) and alternating
  is partial0.085.
- Partial pilot only: key-value associative retrieval, overwrite, distractors,
  repeated-symbol collisions, lengths64/256/1024 not yet measured.

## SC-AB08 runtime/cache (`run_sc_ab08.py`)

Fixed derived sequential transition preact `phi(hW^T+xB^T)` with W1024 QR-orthogonal,
fixed B[1024,4], prefix L=8, extension m=8, inference no_grad on RTX3080,
5 warmups +50 synchronized reps, median/min/max. Cached extension starts from
stored h_L; full prefill replays all16 tokens. `verify_sc_ab04_ab08.py` 10/10.

| dtype | batch | cached extension median ms | full prefill median ms | full/cached ratio | state bytes/seq | analytic tape full vs cached/seq |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 1 | 3.233 | 6.534 | **2.02x** | 4,096 | 131,072 vs 65,536 |
| FP32 | 512 | 5.216 | 11.070 | **2.12x** | 4,096 (batch2,097,152) | 131,072 vs 65,536 |
| BF16 | 1 | 3.282 | 6.781 | **2.07x** | 2,048 | 65,536 vs 32,768 |
| BF16 | 512 | 3.895 | 8.039 | **2.06x** | 2,048 (batch1,048,576) | 65,536 vs 32,768 |

- Cached prefix extension is ~2.02-2.12x faster than full16-token replay with
  exact state equality (max abs diff0.0 all rows); MAC saved50% (8,421,376 vs
  16,842,752).
- BF16 halves state/tape bytes but is only marginally faster at batch1/512 here
  (not a large speed win). Analytic tape counts state+derivative snapshots
  `2*T*N*itemsize`, not full autograd allocator. No matched cached Transformer
  or GRU was compared because interface/params were not matched; this is a
  carry-vs-replay timing result, not an ARC-vs-TF speed claim.

## SC-AB10 selective carry/gate/extra matrices/stability (`run_sc_ab10.py`)

Follows the failed sequential primary (`SC-AB01/03/07`). Same shared 5-seed
regression protocol as SC-AB03 (width64, horizon16, readout times[7,11,15],
800 updates batch128); reference from `sc_pilot_main_runs.csv`: sequential
fixed-prestate `0.000340` pass5/5, packed one-shot `0.000159` pass5/5.
`verify_sc_ab10.py` PASS.

| variant | test NMSE mean | pass/5 | wins vs seq prestate | wins vs packed | params | MAC |
|---|---:|---:|---:|---:|---:|---:|
| AB10 separate ingestion/autonomous W | **0.000132** | 5 | **5/5** | **3/5** | 8,192 | 65,728 |
| AB10 periodic2 W | 0.000199 | 5 | 5/5 | 2/5 | 8,192 | 65,728 |
| AB10 selective per-unit gate | 0.200642 | 0 | 0/5 | 0/5 | 4,224 | 67,776 |
| AB10 orthogonality regularization1e-3 | 0.000336 | 5 | 3/5 | 0/5 | 4,096 | 65,728 |

- **Extra matrices help**: using a separate W for ingestion (steps0-2) vs
  autonomous steps (3-15) lowers error2.57x vs sequential fixed-prestate (5/5
  paired wins) and has lower mean than packed one-shot (3/5 wins, not robust)
  at2x params and same MAC. Periodic2 also improves seq5/5 (1.71x lower) but
  packed only2/5. This is a promising derived-architecture direction, not
  Original ARC and not yet language-tested.
- **Selective gate fails0/5** (0.2006, ~591x worse) at +128 params/+2048 MAC;
  **orthogonality regularization neutral** (0.000336, 3/5 vs seq, 0/5 vs packed).
  Negative/mixed results preserved; cause isolation points to phase/role
  specialization of W rather than gating or orthogonality in this task.

## SC-AB05 extended key-value/overwrite/distractor/long-length (`run_sc_ab05_kv.py`)

Derived fixed-W/phi/B prestate sequential ARC, width64, 2D input channels (key
code ch0, value code ch1), fixed B identity first2 coords, T=4 autonomous steps,
scalar value regression; 5 paired seeds, 800 updates batch128;
`verify_sc_ab05_kv.py` 6/6 PASS.

| task | sequence length(s) | test NMSE mean | pass/5 | note |
|---|---|---:|---:|---|
| assoc2 (2 key-value pairs + query) | L=5 | 0.1414 | 0 | flexible multi-key association fails |
| assoc3 (3 pairs + query) | L=7 | 0.6510 | 0 | fails |
| overwrite2 (2 keys written twice, query latest) | L=9 | **0.000284** | **5** | repeated-key overwrite works |
| distractor (mem key-value + K distractors + query) | L5/L11 seen K2/K8 | 0.000576 / 0.002065 | **5/5** | trained K in {2,4,8} |
| distractor held-out lengths | L33/64/256/1024 | 1.590 / 6.139 / 4.632 / 4.380 | **0/5** | severe long-range failure |

- **Overwrite/repeated-key** is learnable at width64 (5/5 pass, raw MSE1.5e-5),
  while flexible 2/3-key associative retrieval fails0/5 (means0.14/0.65).
- **Distractor memory** works at trained short lengths L5/L11 (5/5 each) but
  collapses at held-out L>=33: raw MSE jumps ~3.1e-5 (L5)/1.1e-4 (L11) to
  0.328 at L64 and ~0.23 at L1024; all long lengths0/5. No long-context
  retention at this width/training protocol.
- This plus the scalar SC-AB05 pilot covers delayed recall/recency/position/
  alternating order/mean, associative retrieval, repeated-key overwrite,
  distractors, width32/64, and held-out lengths up to L1024 (distractor eval);
  long lengths are evaluation extrapolation, not trained long-sequence models.

## SC-AB07 language pointer

Enwik8 byte-level 5-seed language pilot lives in separate study
`research/sc_ab07_enwik8_v1/README.md` (packed vs sequential fixed-prestate;
mixed/negative: seq lower mean test BPB non-robustly2/5, packed token5/5; both
fail unigram/context8-majority baselines).
