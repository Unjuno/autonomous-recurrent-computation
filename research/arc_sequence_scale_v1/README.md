# Pure Original ARC sequence-transduction scaling (v1)

This pilot extends the fixed Original ARC to longer symbolic sequences and multiple
sequence tasks while keeping `arc/core.py` byte-identical (`text_sha256
888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597`). No architecture
or inference change: one-shot input into the initial state, one dense shared `W`,
fixed piecewise-quadratic activation, fixed differential readout (coords 12,13),
no token reinjection, embedding, or learned head.

## Protocol (`sequence_scale_pilot.py`)

- Fixed scalar alphabet of 6 symbols with codes `[-0.75,-0.45,-0.15,0.15,0.45,0.75]`;
  nearest-code decoding to symbols. Input symbols occupy coordinates `0..L-1` once.
- Outputs are the fixed scalar readout at L consecutive internal updates starting at
  update 3 (zero-based columns `2..L+1`, horizon `L+2`), scored by MSE to target codes
  and decoded nearest-code token / whole-sequence exact accuracy.
- Tasks: `copy`, `reverse`, `swap_pairs` (swap adjacent pairs). Lengths 6 and 10;
  widths 28/56/112; seeds 201-203. Split seed `7100+L`, unique sequences:
  train 4096 / val 1024 / test 2048 (test independent).
- Training: Adam lr `1e-3` constant, clip 1.0, batch 32, 2000 updates, FP64 CPU,
  orthogonal initial `W` (seed + 1000), paired batch-index stream per seed.
  Value-gate `val exact >= 0.99` recorded; no test-based selection.

## Original ARC results (`arc_seq_scale_v1_*`)

| task | L | width | params | MAC/ex | test exact median (min) | test pass >=0.99 | test exact 100% | test MSE median | gate>=0.99 |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| copy | 6 | 28 | 784 | 6272 | 1.000 (0.9995) | 3/3 | 2/3 | 2.35e-4 | 750 |
| copy | 6 | 56 | 3136 | 25088 | 1.000 | 3/3 | 3/3 | 6.05e-5 | 250 |
| copy | 6 | 112 | 12544 | 100352 | 1.000 | 3/3 | 3/3 | 2.59e-5 | 250 |
| copy | 10 | 28 | 784 | 9408 | 0.9932 (0.9907) | 3/3 | 0/3 | 1.40e-3 | 2000 |
| copy | 10 | 56 | 3136 | 37632 | 1.000 | 3/3 | 3/3 | 2.42e-4 | 750 |
| copy | 10 | 112 | 12544 | 150528 | 1.000 | 3/3 | 3/3 | 1.03e-4 | 250 |
| reverse | 6 | 28 | 784 | 6272 | 0.9995 (0.9995) | 3/3 | 1/3 | 2.43e-4 | 750 |
| reverse | 6 | 56 | 3136 | 25088 | 1.000 | 3/3 | 3/3 | 4.97e-5 | 250 |
| reverse | 6 | 112 | 12544 | 100352 | 1.000 | 3/3 | 3/3 | 1.55e-4 | 250 |
| reverse | 10 | 28 | 784 | 9408 | 0.9888 (0.9834) | 1/3 | 0/3 | 1.37e-3 | 2000 |
| reverse | 10 | 56 | 3136 | 37632 | 1.000 (0.9995) | 3/3 | 2/3 | 2.39e-4 | 750 |
| reverse | 10 | 112 | 12544 | 150528 | 1.000 | 3/3 | 3/3 | 1.01e-4 | 250 |
| swap_pairs | 6 | 28 | 784 | 6272 | 1.000 | 3/3 | 3/3 | 2.77e-4 | 750 |
| swap_pairs | 6 | 56 | 3136 | 25088 | 1.000 | 3/3 | 3/3 | 4.69e-5 | 250 |
| swap_pairs | 6 | 112 | 12544 | 100352 | 1.000 | 3/3 | 3/3 | 2.34e-5 | 250 |
| swap_pairs | 10 | 28 | 784 | 9408 | 0.9937 (0.9883) | 2/3 | 0/3 | 1.35e-3 | 2000 |
| swap_pairs | 10 | 56 | 3136 | 37632 | 1.000 | 3/3 | 3/3 | 2.34e-4 | 750 |
| swap_pairs | 10 | 112 | 12544 | 150528 | 1.000 | 3/3 | 3/3 | 1.46e-4 | 250 |

Findings at this pilot scale: width 28 learns all L=6 tasks to ~exact but is slightly
below exact on L=10 (median 0.989-0.994 sequence accuracy; 0/3 exact); widths 56 and
112 reach median exact 1.000 on all tasks/lengths, with N56 missing exact-100 on one
reverse L=10 seed (min 0.9995, still passes >=0.99). Wider models also reach the
validation >=0.99 gate in fewer updates (L=6 N56/N112 250 updates vs N28 750; L=10
N56 750, N112 250 vs N28 2000). This is a controlled positive width/longer-horizon
scaling result for the same fixed ARC dynamics, not a natural-language result.

## Compact Transformer baseline (`baselines_seq_transformer.py`)

Same splits, batch-index streams, 2000 updates, batch 32 and Adam lr 1e-3 clip 1.0
as ARC, but cross-entropy on the L output symbols. The baseline is a compact
encoder-decoder Transformer with a non-autoregressive parallel-query decoder
(1 encoder + 1 decoder layer, 4 heads; d12/ff24 for scale 56 and d24/ff48 for
scale 112; a learned output-query embedding for each position). PyTorch GPU with
CUDA-graph replay (graph capture reduces a run from ~21 s to ~5.6 s wall); wall
time is not compared with CPU ARC.

| scale | L | params | MAC/ex | test exact 100% | test median exact | median test CE | val gate>=0.99 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 56 | 6 | 3510 | 20304 | 3/3 every task | 1.000 | 0.00037-0.00039 | 500 |
| 56 | 10 | 3606 | 36720 | 3/3 every task | 1.000 | 0.00037-0.00038 | 500 |
| 112 | 6 | 12774 | 75168 | 3/3 every task | 1.000 | 0.000149-0.000151 | 250 |
| 112 | 10 | 12966 | 131040 | 3/3 every task | 1.000 | 0.000156-0.000164 | 250 |

Comparison at matched scale (12 task/length cells):

- The compact Transformer reaches **exact 100% test accuracy 3/3 in all 12 cells**,
  matching ARC N112 (also 3/3 exact every cell) and slightly exceeding ARC N56
  (which is >=0.99 in every cell and exact-100% on 17/18 seeds; one reverse-L10
  seed is min 0.9995).
- Budgets are comparable but not identical: the Transformer uses **fewer MAC/ex
  than ARC N56/N112 in every cell** (0.75-0.98x ARC MAC) while using slightly
  more parameters (1.02-1.15x ARC params). ARC is therefore **not** compute-
  superior on these synthetic sequence tasks; its advantage over the Transformer
  is only a small parameter reduction at N56, offset by higher MAC. This is an
  important negative/boundary result against a frontier-superiority reading.
- ARC's own width scaling remains real: N28 is exact on L6 but median exact
  ~0.989-0.994 on L10 (6/9 seeds pass >=0.99), while N56/N112 pass >=0.99 3/3
  everywhere. The compact Transformer also already solves these 6-symbol
  permutations at this scale, so the tasks do not isolate an ARC-only capability.
- The Transformer uses a different supervision objective (CE vs scalar-code MSE)
  and parallel decoder; cross-tokenizer/output decoding is fixed nearest-code for
  ARC and argmax for CE. Baseline is compact (1+1 layer), not a frontier-scale LM.

## Limits

Fixed 6-symbol synthetic permutations, scalar-code input/output, fixed start time 3
(no free stopping, variable length, or token reinjection), 3 seeds, 2000 updates,
CPU FP64 ARC vs GPU PyTorch Transformer (wall not compared); compact not
frontier-scale baselines; no language/frontier claim. See
`verify_sequence_scale.py` for artifact checks (**16/16 PASS**).
