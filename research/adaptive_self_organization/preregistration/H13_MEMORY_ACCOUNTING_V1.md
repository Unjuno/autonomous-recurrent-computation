# H13 memory accounting v1 — zero-learning verification preregistration

Status: fixed before running the final verification. Date 2026-12-16
Asia/Tokyo. This is a **zero-new-learning** arithmetic / structural check of
the memory formulas in the re-shared document 「〈本論〉ARCの構造的優位性と
報酬設計」. It creates no new task-learning attempts and does not change the
ARC-AOS ledger (currently 1,244/2000).

## Source claims checked

The source document defines, for batch size 1, one ARC state vector, equal
numeric precision, fixed model width / layer count:

- `M_KV = 2 L S D_KV b` (Transformer KV cache capacity in bytes)
- `M_ARC = N b` (ARC persistent state capacity in bytes)
- hence Transformer persistent state is `O(S)` and ARC is `O(1)` in context
  length `S` when `L, D_KV, N, b` are fixed;
- numerical example: `S = 32,768` tokens, `L = 32` layers, `D_KV = 1024`,
  `N = 4096`, FP16/BF16 (`b = 2` bytes): Transformer KV cache `4.00 GiB`,
  ARC persistent state `8.0 KiB`;
- stated exclusions: model weights, temporary buffers, vocabulary output and
  additional memory mechanisms are not included; equal quality is not assumed.

## Fixed protocol

- Use exact integer byte arithmetic and the binary unit definitions
  `1 KiB = 2^10 bytes`, `1 GiB = 2^30 bytes`.
- Main values: `L=32`, `S=32768`, `D_KV=1024`, `N=4096`, `b=2`.
- Scaling check: `S in {1024, 4096, 32768, 131072}` with all other parameters
  fixed; verify that `M_KV(S)` is proportional to `S` and `M_ARC` is constant.
- Structural statement: for fixed `L, D_KV, N, b`, `M_KV` is linear in `S`
  (`O(S)`) and `M_ARC` is independent of `S` (`O(1)`).
- Decision rule: PASS iff the main `M_KV`, `M_ARC`, GiB/KiB conversions and
  KV/ARC ratio equal the documented values exactly, and the scaling table
  satisfies `M_KV(2S) = 2 M_KV(S)` and `M_ARC(S) = const`. Any mismatch is
  FAIL; no rule change after seeing results.
- Independent verification: a separate script reloads the JSON/CSV/manifest,
  recomputes every value, checks the scaling properties and file hashes.

## Limits and non-claims

This verifies only arithmetic, unit consistency and the conditional `O(S)` vs
`O(1)` persistent-state statement under the document's assumptions. It does
**not** verify a language model, long-context retrieval, long-range dependency
retention, equal quality, inference time, compute/MAC savings, or the
information-theoretic limits of fixed-capacity finite-precision state. The
document itself states these are unverified. No architecture or `arc/core.py`
change is made; `arc/core.py` is hashed only to confirm it is unchanged.

## Artifacts

- `src/h13_memory_accounting.py` — measurement.
- `src/h13_memory_accounting_verify.py` — independent replay.
- `experiments/h13_memory_accounting_v1/` — `result.json`, `scaling.csv`,
  `h13_manifest.json`, verifier output, `README.md`.
- `reports/H13_MEMORY_ACCOUNTING_V1.md` — result report.
