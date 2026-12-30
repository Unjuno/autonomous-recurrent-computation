# Longer-sequence Original ARC scaling + matched-budget 2+2L Transformer (v1)

Pure Original ARC (`arc/core.py` unchanged, text SHA256
`888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597`) on
length-16 symbolic sequence transductions, compared with a **deeper 2 encoder +
2 decoder layer Transformer** matched in parameter count and analytic MAC per
example. Derived benchmark pilot only.

## Protocol (`long_sequence_pilot.py`)

- Length L=16, 6-symbol alphabet codes `[-0.75,-0.45,-0.15,0.15,0.45,0.75]`;
  nearest-code decoding. Input symbols are placed once in the first 16 state
  coordinates **excluding fixed readout coordinates 12,13** (slots
  `0..11,14..17`). Outputs read at update 3 onward: zero-based columns 2..17,
  horizon 18. No token reinjection/embedding/head.
- Tasks copy, reverse, swap_pairs; train 4096 / val 1024 / test 2048 unique
  sequences (data seed 7216); widths 56/112/224; fresh seeds 301-303; batch32;
  FP64 CPU; Adam lr1e-3 clip1; 2000 updates; orthogonal init; no test selection.
- 27 ARC runs. Params `w^2`; MAC/ex `18*w^2` (56,448 / 225,792 / 903,168 for
  N56/112/224).

## Stronger Transformer baseline (`baselines_seq_transformer2l.py`)

- Same data/splits/batch streams/2000 updates/Adam lr1e-3 clip1; cross-entropy
  on 16 output symbols. Parallel output-query decoder, **2 encoder + 2 decoder
  layers**, CUDA-graph trainer on GPU.
- Dimensions chosen so inference MAC/ex and parameters both match ARC closely:

| scale | d | heads | ff | params TF / ARC | MAC/ex TF / ARC |
|---:|---:|---:|---:|---:|---:|
| 56 | 8 | 4 | 8 | 2,822 / 3,136 (-10.0%) | 58,112 / 56,448 (+2.9%) |
| 112 | 16 | 4 | 38 | 12,638 / 12,544 (+0.7%) | 226,816 / 225,792 (+0.5%) |
| 224 | 32 | 8 | 100 | 53,526 / 50,176 (+6.7%) | 904,192 / 903,168 (+0.1%) |

Because updates and per-example MAC are matched within 3%, the forward-MAC ×
updates training-budget proxy is also matched within 3% (same batch 32).
Analytic MAC excludes elementwise activations/softmax/norm; wall time is GPU
PyTorch vs CPU ARC and is not compared.

## Results (`arc_long_seq_v1_*`, `arc_long_seq_tf2l_v1_*`)

Median test whole-sequence exact accuracy; pass counts over 3 seeds.

| scale | task | ARC median (pass>=.99, exact 100%) | TF2L median (pass>=.99, exact 100%) |
|---:|---|---|---|
| 56 | copy | **0.9951** (3/3, 0/3) | 0.9253 (1/3, 1/3) |
| 56 | reverse | **0.9980** (3/3, 0/3) | 0.9956 (2/3, 1/3) |
| 56 | swap_pairs | **0.9966** (3/3, 0/3) | 0.9629 (1/3, 1/3) |
| 112 | copy | **1.0000** (3/3, 3/3) | **1.0000** (3/3, 3/3) |
| 112 | reverse | **1.0000** (3/3, 3/3) | **1.0000** (3/3, 3/3) |
| 112 | swap_pairs | **1.0000** (3/3, 3/3) | **1.0000** (3/3, 2/3) |
| 224 | copy | **1.0000** (3/3, 2/3) | **1.0000** (3/3, 3/3) |
| 224 | reverse | **1.0000** (3/3, 3/3) | **1.0000** (3/3, 3/3) |
| 224 | swap_pairs | **1.0000** (3/3, 3/3) | **1.0000** (3/3, 3/3) |

Findings:

- ARC passes >=0.99 in **all 9 task-width cells 3/3**; N112 reaches exact 100%
  9/9 seeds; N224 reaches 8/9 exact (copy 2/3, reverse/swap 3/3); N56 has no
  exact-100 runs but remains >=0.9937 (median 0.995-0.998).
- At matched scale 56, the deeper 2+2L Transformer is less reliable: pass>=.99
  only 4/9 seeds vs ARC 9/9, with copy/swap medians 0.925/0.963. This is a
  small-width matched-budget advantage for ARC (though TF2L has 10% fewer params
  and 2.9% more MAC).
- At scales 112/224, the deeper Transformer matches the ARC pass rate and edges
  or ties exact-100 counts (N112: ARC 9/9 vs TF 8/9; N224: ARC 8/9 vs TF 9/9).
  Thus on these longer synthetic permutations **ARC has no compute efficiency
  advantage at the larger matched budgets**; at best parity, and the compact
  Transformer of `research/arc_sequence_scale_v1` already matched ARC at L10.
- ARC's own width scaling remains positive in reliability: N56 gate>=.99 median
  1750-2000 updates -> N112 750 -> N224 250; N56 exact ~0.996-0.998 -> N112/224
  ~1.000.

## Follow-up: EMA(0.99) on L=16 sequences (`long_sequence_ema_pilot.py`)

Same protocol/data/init/batch streams as above, retrained with raw and EMA(0.99)
weights evaluated from each identical trajectory (`arc_long_seq_ema_v1_*`).
Raw final metrics reproduce committed `arc_long_seq_v1_*` exactly (verifier
check).

- **EMA lowers median test MSE in all 9 task-width cells with 3/3 paired MSE
  wins in every cell**:
  - N56: copy `0.00117 -> 0.00112`, reverse `0.00107 -> 0.00100`, swap
    `0.00113 -> 0.00113`; exact medians `0.9951 -> 0.9961` (copy) and
    `0.9966 -> 0.9971` (swap), reverse unchanged `0.9980`.
  - N112: exact medians remain 1.0000; MSE drops e.g. copy `3.32e-4 -> 2.09e-4`,
    swap `2.97e-4 -> 2.10e-4`.
  - N224: exact medians remain 1.0000; MSE drops e.g. copy `2.78e-4 -> 6.05e-5`
    (~4.6x lower), swap `2.55e-4 -> 6.26e-5` (~4.1x lower); copy exact-100
    seeds improve **2/3 -> 3/3**.
- No inference cost, parameters, or MAC added; training-side EMA only.
  `verify_long_sequence_ema.py`: **9/9 PASS**.

## Verification

`verify_long_sequence.py`: **17/17 PASS** (core hash, 27+27 run matrices,
input-slot/length/accounting/update checks, summary/CSV/curve consistency,
matched-budget tolerance, and exact pass/fail dominance checks).

## Limits

Fixed 6-symbol synthetic permutations, scalar code IO, 3 seeds; 2+2L compact
Transformer is stronger than the previous 1+1L baseline but still not a
frontier-scale language model; GPU ARC baseline wall time not measured against
CPU PyTorch; analytic MAC proxy excludes elementwise ops. No natural-language or
frontier claim.
