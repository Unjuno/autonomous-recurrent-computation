# H13 memory accounting v1 — zero-learning verification experiment

Status: **COMPLETE — PASS** (verdict
`H13_MEMORY_ACCOUNTING_EXACT; CONDITIONAL_OS_VS_O1_VERIFIED`; independent
verifier **PASS 7/7**). Zero new learning attempts; ARC-AOS ledger unchanged at
**1,244/2000**.

Files:

- [`result.json`](result.json): parameters, recomputed formulas and verdict.
- [`scaling.csv`](scaling.csv): context lengths 1,024 / 4,096 / 32,768 /
  131,072 with KV bytes, GiB, ARC bytes, KiB and ratio.
- [`h13_manifest.json`](h13_manifest.json): frozen SHA256 for 7 files
  (preregistration, 3 scripts, result, scaling CSV, unchanged `arc/core.py`).
- [`verification.json`](verification.json): independent verifier output.
- Preregistration: [`../../preregistration/H13_MEMORY_ACCOUNTING_V1.md`](../../preregistration/H13_MEMORY_ACCOUNTING_V1.md)
- Full report: [`../../reports/H13_MEMORY_ACCOUNTING_V1.md`](../../reports/H13_MEMORY_ACCOUNTING_V1.md)

## Question

The re-shared source document states `M_KV = 2 L S D_KV b`, `M_ARC = N b`,
`Transformer O(S)`, `ARC O(1)` for fixed model dimensions, and the example
`S=32,768`, `L=32`, `D_KV=1024`, `N=4096`, b=2 bytes (FP16/BF16):
Transformer KV cache 4.00 GiB, ARC persistent state 8.0 KiB. Does the exact
byte arithmetic, unit conversion and scaling statement hold?

## Results

| Quantity | Exact bytes | Documented value |
|---|---:|---:|
| Transformer KV cache (`2*32*32768*1024*2`) | 4,294,967,296 | 4.00 GiB (exact) |
| ARC persistent state (`4096*2`) | 8,192 | 8.0 KiB (exact) |
| KV / ARC ratio at `S=32,768` | 524,288 | — |

With `L, D_KV, N, b` fixed, scaling across `S={1024, 4096, 32768, 131072}`
gives `M_KV` proportional to `S` and `M_ARC` constant, matching the stated
`O(S)` vs `O(1)` persistent-state statement under the document's assumptions
(batch size 1, one ARC state vector, same numerical precision, excluding model
weights, temporary buffers, vocabulary output and extra memory). Equal quality
is not assumed and was not tested.

## Limits

This is an arithmetic/unit and conditional persistent-state scaling check.
It does **not** verify a language model, equal-quality performance,
long-range dependency, exact retrieval, long-context understanding, inference
time/MACs, or information-theoretic/capacity limits of fixed-size finite-
precision state. Those H13/R15 capability questions remain NOT_VERIFIED.

## Reproduction

```powershell
python research\adaptive_self_organization\src\h13_memory_accounting.py
python research\adaptive_self_organization\src\h13_manifest.py
python research\adaptive_self_organization\src\h13_memory_accounting_verify.py
```
