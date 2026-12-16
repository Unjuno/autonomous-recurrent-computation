# H11/R14/R15 token-I/O parity long-context prototype v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered L-series prototype (not modifying frozen ARC-AOS baseline).
Bounded new learning attempts: **3**; ledger 1,352 -> **1,355/2,000** (remaining 645).

## Scope

Minimal token-I/O and long-context test for H11/R14/R15: replace one-shot
input with per-step token embedding input into a fixed-state dense recurrent
prototype, keep the fixed readout `(h[12]-h[13])/sqrt(2)`, and test binary
parity of length-8 sequences and length generalization to 16/32/64/128 tokens.
This is a tiny synthetic proxy, not language modeling and not KV-cache-free
language capability.

## Frozen design

- Fresh data seed `2026123200`; fresh model seeds `2026123201..3203`; width
  N=14; state update `h_{t+1}=phi(W h_t + E[x_t])`, phi = frozen bounded
  piecewise-quadratic `arc/core.py` value branch reimplemented in torch (no
  bias); W dense asymmetric 14×14, token embedding E 2×14 (binary tokens 0/1),
  h0=0; readout fixed `(h[12]-h[13])/sqrt(2)` scalar logit; target ±1 parity.
  Parameter count = 196 + 28 = 224.
- Dataset: deterministic Bernoulli bitstrings from data seed; train 2048 and
  validation 512 at length 8; independent test sets 1024 each at lengths
  8/16/32/64/128 (fresh RNG stream). Raw data NPZ hashed in pre-run manifest.
- Train 5,000 updates, batch 64, Adam lr 0.003, gradient clip 1.0, MSE loss on
  ±1 parity; validation every 500 updates; final test at all lengths with no
  further training; single CPU thread; save checkpoints/records externally.

## Frozen decision rules

- Per-run success: status `ok` and final validation accuracy at length 8
  >= 0.90.
- `H11_PARITY_LEARNED` iff all 3 seeds have final validation accuracy at
  length 8 >= 0.90 (max over time; report final too); otherwise
  `H11_PARITY_NOT_LEARNED`.
- If learned, `H11_LENGTH_GENERALIZATION_SUPPORTED` iff median test accuracy
  at length 32 >= 0.80 **and** at length 64 >= 0.70 **and** at length 128 >=
  0.65; otherwise `H11_LENGTH_GENERALIZATION_NOT_SUPPORTED`.
- Report accuracy and MSE at every length, all runs, no threshold changes.

## Limits

Binary parity only; one tiny width/model; fixed readout; no natural language,
vocabulary output, attention/KV-cache baseline, memory-capacity bound,
information-theoretic limit, or broad H11/R14/R15 claim. Negative or positive
outcome is a narrow prototype only; any follow-up needs a new preregistered
version within remaining 645/2,000 attempts.

## Artifacts

- `src/h11_freeze.py`, `src/h11_token_parity_model.py`, `src/h11_runner.py`,
  `src/h11_archive_manifest.py`, `src/h11_verify.py`,
  config `configs/h11_token_io_parity_v1.json`,
  `experiments/h11_token_io_parity_v1/`, report `reports/H11_TOKEN_IO_PARITY_V1.md`.
