# H11/R14/R15 token-I/O last-token recall v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered L-series prototype. Bounded new learning attempts: **3**; ledger
1,364 -> **1,367/2,000** (remaining 633).

## Scope

Minimal online token-I/O and length-generalization test (stronger than the failed
parity prototype): fixed-state dense recurrent prototype consumes binary token
streams one at a time and outputs the last token at the end; train length 8 and
test lengths 8/16/32/64/128. Not language, not KV-cache-free language.

## Frozen design

- Fresh data seed `2026123400`; fresh model seeds `2026123401..3403`; width 14;
  state update `h_{t+1}=phi(W h_t + E[x_t])` using the frozen safe-clamped
  piecewise-quadratic phi module (`src/h11_token_parity_model_v2.py`,
  imported unchanged), dense W 14×14, binary token embedding E 2×14, h0=0,
  fixed readout `(h[12]-h[13])/sqrt(2)`, 224 params; target ±1 = last token
  bit (1 → +1, 0 → -1).
- Data: deterministic Bernoulli bitstrings data seed; train 2048/val512 at L=8;
  independent test 1024 each at L=8/16/32/64/128; dataset hashed pre-run.
- Train 5000 updates, batch64, Adam lr0.003, clip1.0, MSE loss, validation every
  500; final tests at all lengths; CPU single thread; checkpoints/records external.
- **Rules:** per-run success val acc(L8) >=0.90; `H11_LAST_TOKEN_LEARNED` iff
  all 3 seeds >=0.90. If learned, `H11_LAST_TOKEN_LENGTH_GENERALIZATION_SUPPORTED`
  iff median test acc >=0.80 at L32, >=0.70 at L64, >=0.65 at L128; else NOT_SUPPORTED.
  No thresholds changed after results.

## Limits

Binary last-token recall only; tiny width14 fixed-state token-I/O prototype;
no vocabulary output, language, KV-cache baseline, capacity/information bound
or broad H11/R14/R15 claim. Any follow-up must be a new preregistered version
within remaining 633/2,000 attempts.

## Artifacts

`src/h11_last_freeze.py`, `src/h11_last_runner.py`,
`src/h11_last_archive_manifest.py`, `src/h11_last_verify.py`,
config `configs/h11_last_token_v1.json`,
`experiments/h11_last_token_v1/`, `reports/H11_LAST_TOKEN_V1.md`.
