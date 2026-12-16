# H11/R14/R15 vocabulary-output last-token prototype v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered L-series prototype. Bounded new learning attempts **3**; ledger
1,379 -> **1,382/2,000** (remaining 618).

## Scope

Minimal vocabulary-output/long-context prototype: fixed-state dense recurrent
model reads a length-L token sequence over vocabulary {0,1,2,3} and outputs
4 fixed-readout logits for the final token class (learned token embedding E
4×14, dense W 14×14 shared, fixed bounded phi, h0=0; readout logits =
[(h0-h1),(h2-h3),(h4-h5),(h6-h7)]/sqrt2; no learned output head). Train L=8,
test lengths 8/16/32/64/128. Not language and not a full vocab-output ARC model.

## Frozen design

- Fresh data seed `2026123700`; model seeds `2026123701..3703`; tokens uniform
  in {0,1,2,3}; train 2048 / val 512 at L=8; test 1024 each length 8/16/32/64/128;
  deterministically hashed dataset in pre-run manifest.
- Width 14, params W196+E56=252; 3000 updates, batch64, Adam lr0.003, clip1.0,
  MSE loss between 4 logits and one-hot last-token target, CPU single thread,
  validation every 500; save checkpoints/records externally.
- **Verdict:** per-run success val accuracy (argmax of 4 logits = last token)
  >=0.90; `H11_VOCAB_LEARNED` iff all 3 seeds >=0.90. If learned,
  `H11_VOCAB_LENGTH_GENERALIZATION_SUPPORTED` iff median test accuracy >=0.80
  at L32, >=0.70 at L64, >=0.65 at L128; else NOT_SUPPORTED. No changes after
  results.

## Limits

Toy vocabulary-4 last-token recall only; fixed readout pairs on 8 of 14
coordinates; no language modeling, semantic/syntactic generalization,
KV-cache baseline, capacity bound or broad H11/R14/R15/final-target claim.

## Artifacts

`src/h11v_freeze.py`, `src/h11_vocab_model.py`, `src/h11v_runner.py`,
`src/h11v_archive_manifest.py`, `src/h11v_verify.py`,
config `configs/h11_vocab_v1.json`, `experiments/h11_vocab_v1/`,
`reports/H11_VOCAB_V1.md`.
