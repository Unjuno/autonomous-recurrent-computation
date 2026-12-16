# H13 memory accounting v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Preregistration:
[`../preregistration/H13_MEMORY_ACCOUNTING_V1.md`](../preregistration/H13_MEMORY_ACCOUNTING_V1.md);
experiment index:
[`../experiments/h13_memory_accounting_v1/README.md`](../experiments/h13_memory_accounting_v1/README.md);
source check: [`R11_SOURCE_CHECK_2026_12_16.md`](R11_SOURCE_CHECK_2026_12_16.md).

## Verdict

**PASS (zero-new-learning arithmetic / scaling verification)**. The formulas
and the numerical example in the re-shared source document are exact under the
stated assumptions:

- `M_KV = 2 L S D_KV b` with `L=32`, `S=32768`, `D_KV=1024`, `b=2` bytes gives
  `4,294,967,296` bytes = **4.00 GiB** (binary GiB).
- `M_ARC = N b` with `N=4096`, `b=2` gives `8,192` bytes = **8.0 KiB**.
- Ratio at that context length: **524,288x**.
- With `L, D_KV, N, b` fixed, `M_KV` is linear in `S` and `M_ARC` is constant
  across `S in {1024, 4096, 32768, 131072}` (`O(S)` vs `O(1)` persistent
  state), as stated.

Independent verifier `src/h13_memory_accounting_verify.py`: **PASS 7/7**
(version/zero learning, main formula recomputation, documented constants and
assumptions, scaling CSV recomputation, 7 manifest hashes including unchanged
`arc/core.py`, verdict and final-check consistency). Manifest:
`experiments/h13_memory_accounting_v1/h13_manifest.json`; output:
`verification.json`. New learning attempts: **0**; ledger remains
**1,244/2000**.

## Scope and limits

Verified: byte arithmetic, unit conversions (`1 KiB = 2^10`, `1 GiB = 2^30`),
the conditional `O(S)` vs `O(1)` persistent-state statement, and the
document's stated exclusions (model weights, temporary buffers, vocabulary
output, extra memory mechanisms; equal quality not assumed).

**Not verified** by this check: existence of a working language model, equal
quality to Transformers, long-range dependencies, exact retrieval, memory
retention/context understanding, inference time or MAC scaling, finite-state
information-theoretic limits, or comparisons against Transformer, Looped
Transformer, Mamba, RWKV and prior ARC. The source document itself marks these
as unverified; H13 capability status remains partial/theoretical, and R15
(language-level KV-cache-free context processing and its limits) remains
NOT_VERIFIED.

## Reproduction

```powershell
python research\adaptive_self_organization\src\h13_memory_accounting.py
python research\adaptive_self_organization\src\h13_manifest.py
python research\adaptive_self_organization\src\h13_memory_accounting_verify.py
```
