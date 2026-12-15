# ARC-AOS Task 1 engine review

## 1. Verdicts and scope

**Specification: PASS. Code quality: Approved.**

| Severity | Findings |
| --- | --- |
| Critical | None found. |
| Important | None found. |
| Minor | None found. |

This is a static review of implementation commit `7b9b75f13802fa96e53473fde572d8b9330394c5`, using the supplied `review-42b795e..7b9b75f.diff`, Task 1 brief, Task 1 report, and original `../../arc/core.py` as the activation and baseline reference. The inspected implementation comprises `src/model.py`, `src/__init__.py`, and `src/model_selfcheck.py`. The brief's global constraints and the agreed optional `compute_grad_c=True` addition are binding.

No numerical checks, learning runs, or benchmarks were executed in this review. No implementation files were edited. The parent separately reports 49 PASS results from the independent Phase 0 verifier; that is supporting reported evidence, not a substitute for the source inspection below.

## 2. Specification evidence

| Requirement | Source evidence | Review conclusion |
| --- | --- | --- |
| Exact original activation | `src/model.py:52-66`; original `../../arc/core.py:9-21` | The branch boundaries, rational-tail constants, central polynomial, and all first derivatives match the immutable reference arithmetic. Suppression of expected extreme-tail overflow does not change the formulas. |
| Exactly eight prescribed anchored cubic functions | `src/model.py:29-38`, `79-106` | The nine centers and half-unit spacing match the brief. The retained indices exclude only the central raw spline. Both adjacent anchor weights are one quarter; all other anchor weights are zero. Values and derivatives use the same anchoring, and the derivative includes the reciprocal spacing. |
| Compact support, origin anchoring, regularity | `src/model.py:84-92` | The truncated cubic construction is zero outside each raw spline's support. Removing the central component by a linear combination preserves twice-continuous differentiability and cannot enlarge the support beyond the specified interval. The exact origin values cancel under the specified weights. |
| Dense shared recurrent weights; one initial input; synchronous updates | `src/model.py:137-177` | The state starts from the input, and every update uses the same entire weight matrix and preceding state. There is no subsequent input injection, diagonal suppression, sparsity mask, router, gate, or attention mechanism. |
| Fixed readout | `src/model.py:27-28`, `171`, `258-259` | Forward output and reverse injection use the required coordinates and normalization. No readout parameters exist. |
| Kind-dependent coefficient shapes and sharing | `src/model.py:120-128`, `163-168` | Baseline kinds require empty coefficient matrices; A1 broadcasts one shared row; A2/A3 use per-neuron rows. No coefficient projection, regularization, or activation clamp is introduced. |
| Zero-initialized learned correction remains learnable | `src/model.py:161-168`, `260-263`; `src/model_selfcheck.py:117-151` | The engine evaluates basis values even when coefficients are zero and computes the coefficient learning signal from them. Initialization belongs to the caller; the engine must also accept later learned coefficients. The self-check explicitly checks the nonzero learning signal at zero initialization. |
| Output-only loss and correct normalization | `src/model.py:202-219`, `243-253` | Only selected output columns enter the residual. Disabled teachers are removed before averaging; normalization includes the batch and active output count, with no extra neuron average. Target columns and inverse variances remain aligned even when active times are unsorted. |
| Exact shared-parameter BPTT | `src/model.py:254-268` | The coefficient contraction uses the state adjoint before the activation-chain multiplication. A1 sums over batch and neurons; A2/A3 sum over batch only. Weight contributions use the preactivation adjoint and preceding state, accumulate across all times, and propagate backward with the same shared weights. |
| `compute_grad_c=False` | `src/model.py:222`, `254`, `260-266` | The flag guards only coefficient-gradient contractions. The coefficient-gradient buffer therefore remains zero, while the rollout, loss, activation derivative, weight-gradient accumulation, and adjoint propagation execute unchanged. This directly satisfies the agreed addition. |
| Diagnostic cache | `src/model.py:143-177`, `189-199` | Public cached forwards expose the initial and recurrent states, preactivations, anchored basis, and full activation derivative. Baseline diagnostics also expose basis values; private baseline training avoids unused basis evaluation. No cache value is used as a hidden-state target. |
| Required public API and FP64 execution | `src/model.py:41-49`, `96`, `182`, `222`; `src/__init__.py:3-21` | Required entry points are exported, array shapes are consistent with the brief, and real numeric inputs are converted to NumPy FP64. Inputs are read without mutation. |

## 3. Numerical and code-quality reasoning

The reverse loop has the required order: direct output dependence is added to the state adjoint; coefficient partial derivatives are accumulated from that adjoint; the full activation derivative produces the preactivation adjoint; then weight and previous-state derivatives are formed. This order is essential because coefficient partial derivatives do not include the activation-chain factor. The implementation preserves that distinction.

The basis derivative differentiates the same truncated-power expression as the value function. Its sign factor handles reflection around each center, and its spacing factor differentiates the scaled argument. Anchoring subtracts the corresponding central derivative as well as the central value. The reported independence argument is valid: successive leftmost nonzero support intervals force the raw-spline coefficients to vanish, and a vanishing combination of anchored splines expands into a vanishing combination of those independent raw splines.

Dimension check: all problem quantities are dimensionless under the brief. The loss and both parameter gradients are therefore dimensionless. The two matrix products in the reverse loop produce a square weight gradient and a previous-state adjoint with the same shape as the state, respectively; the coefficient reductions produce precisely the validated coefficient shapes.

Input validation rejects incompatible shapes, nonfinite data, invalid teacher selections, and nonpositive inverse variances. Finite-check boundaries reject nonfinite recurrence values, losses, and returned gradients. No code path silently repairs a failed numerical result by clipping coefficients or altering the model.

The focused checks cover original-activation joins, spline values and derivatives, zero-correction agreement with the reference, every A1/A2 parameter coordinate, sharing semantics, frozen-A3 skip equivalence, architecture/cache identities, and malformed arguments (`src/model_selfcheck.py:24-30`, `64-104`, `117-243`, `246-319`). Their prescribed tolerances precede execution in the source. These are appropriate implementation checks; their results are reported by the implementer, not newly measured in this review.

The Task 1 operation model is consistent with the inspected arithmetic. In particular, it includes spline derivatives during prediction, frozen-spline evaluation, the final previous-state adjoint product even though the input derivative is not returned, and the adaptive basis cache retained when coefficient gradients are suppressed. Those are disclosed costs, not specification defects. The report also correctly keeps clipping and Adam costs separate from engine execution.

## 4. Integration boundaries and remaining uncertainty

This approval covers the engine and focused checks, not subsequent training or research conclusions. The runner must still supply zero initial coefficients for A1/A2, fixed random coefficients for A3, exclude A3 coefficients from optimizer and clipping state, use the authorized data and optimizer settings, and count actual diagnostic and optimization work. A4 width selection is also a caller responsibility.

The code inspection establishes neither task-learning efficacy nor long-horizon stability or hardware speed. Finite-difference evidence is limited to the reported probes and FP64 environment; the separately reported independent verifier provides additional numerical evidence. No new benchmark claim is made here.

Related application areas are numerical analysis (piecewise-function derivative validation), optimization (shared-parameter adjoints and frozen parameters), and systems measurement (actual arithmetic, retained caches, and optimizer cost).

## 5. ERROR CHECK and handoff question

- No critical, important, or minor defect found in the supplied Task 1 change.
- Specification verdict: **PASS**.
- Code-quality verdict: **Approved**.
- Numerical checks rerun during this review: **none**.
- Files written during this review: this report only.

Next question for integration: does the runner preserve zero initialization and A3 freezing while counting the exact engine, diagnostic, clipping, and Adam work it actually executes?
