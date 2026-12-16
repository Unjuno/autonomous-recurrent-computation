# H11/R14/R15 vocabulary-output first-token retention v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered L-series prototype. Bounded new learning attempts **3**; ledger
1,382 -> **1,385/2,000** (remaining 615).

## Scope

Stronger than last-token recall: a fixed-state token-I/O prototype reads a
vocabulary-4 sequence and must retain the **first** token through later random
distractor tokens, outputting 4 fixed-readout logits for the first token class.
Train L=8, test lengths 8/16/32/64/128. Tiny synthetic memory prototype, not
language and not KV-cache-free language capability.

## Frozen design

- Fresh data seed `2026123800`; model seeds `2026123801..3803`; tokens uniform
  {0,1,2,3}; target = first token class (one-hot, argmax class), all later
  tokens random distractors; train 2048 / val 512 at L=8; test 1024 each at
  L=8/16/32/64/128; dataset raw SHA256 in pre-run manifest.
- Model `src/h11_vocab_model.py` unchanged: W 14×14, E 4×14, fixed bounded phi,
  h0=0, 4 fixed readouts; 252 params. 3000 updates, batch64, Adam lr0.003,
  clip1.0, MSE to one-hot first-token target, CPU single thread, validation
  every 500; checkpoints/records external.
- **Rules:** per-run success val acc >=0.90; `H11_FIRST_TOKEN_LEARNED` iff all
  3 seeds >=0.90. If learned, `H11_FIRST_TOKEN_LENGTH_GENERALIZATION_SUPPORTED`
  iff median test acc >=0.80 at L32, >=0.70 at L64, >=0.65 at L128; else
  NOT_SUPPORTED. No threshold changes after outcomes.

## Limits

Toy vocab-4 first-token retention with random distractors only; no language,
semantics, KV-cache baseline, capacity bound or broad H11/R14/R15/final-target
claim. Any follow-up is a new preregistered version within 615 attempts.

## Artifacts

`src/h11f_freeze.py`, `src/h11f_runner.py`, `src/h11f_archive_manifest.py`,
`src/h11f_verify.py`, config `configs/h11_first_token_v1.json`,
`experiments/h11_first_token_v1/`, `reports/H11_FIRST_TOKEN_V1.md`.
