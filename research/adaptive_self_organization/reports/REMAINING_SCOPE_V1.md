# Remaining architecture-dependent work — scope v1 (2026-12-16)

Zero-learning scoping only. Ledger 1,373/2,000; remaining 627 attempts. This
document fixes what is NOT verified, what a valid next preregistered study
would require, and what is out of scope for the current frozen checkpoints.

## Unverified items (no positive claim)

| Item | Why not verified | Next valid design (new preregistration required) |
|---|---|---|
| H08/R07 autonomous basis | only hand-specified basis (H08/H09 study); no discovery of primitive type/count | unsupervised/disentangled basis discovery with held-out composition tests, basis-ablation/interchange metrics, 3+ fresh seeds |
| H10/R11 ARC JEPA adaptation | only tiny MLP JEPA proxy negative; no ARC latent prediction | new ARC state-prediction objective on paired computational views with stop-gradient target encoder, paired held-out rule test, explicit state-alignment vs rule-agreement metrics |
| H11/R14/R15 language/KV | only toy last-token/parity prototypes; no language model or vocabulary I/O | token input + vocabulary output prototype, artificial grammar/copy/retrieval splits, length extrapolation to >=4x train, exact-retrieval and capacity curves; compare fixed-state baselines |
| H15/R16 broad architecture | only 3 minimal Looped TF pilots (quality/lr/size); no tuned Transformer/Mamba/RWKV/RNN | matched parameter/MAC/tuned grid, equal-quality same-hardware comparisons, at least multiple tasks/seeds, predeclared tuning split |
| R17 scaling laws | only 3-point N14/N28 descriptive ARC pilot | widths/K/horizon/sharing-rate grid, theoretical bounds + empirical scaling, separate shareable vs independent tasks |
| H06/R05 movement cost/circuit sharing | only mean|W| wiring proxy; no duplication-vs-transport economics | operational definition of functional equivalence and movement cost in dense W, module/ablation sharing tests, contention conditions |
| H04/H14/R10/R12 circuit-level | only coefficient-row tying, dense L1 proxy, effective-neuron proxy | causal circuit ablation, shared-path measurement, reward for path/width reduction with equal-quality gate; separate transfer/forgetting tests |
| H03 anomaly-triggered plasticity | only time-scheduled freezing; no degradation detector | learned anomaly trigger + fix/re-adapt protocol with held-out drift events and false-trigger audit |
| Final targets (1/10 params, 1/10 MAC, 3x speed, KV-free, cumulative reuse, autonomous formation) | none achieved/measured | end-to-end benchmark vs equal-quality Transformer and baselines with full resource accounting |

## Non-claims

- No item above is verified, and no positive result is implied by prior negative
  or narrow proxies.
- No new training is launched by this scope document; ledger stays 1,373/2,000.
- All future studies require a new separately preregistered version with fresh
  seeds, bounded attempts <=627, frozen pre-run manifest, preserved failures,
  and independent verifier; frozen prior manifests must not be edited.
- `arc/core.py` unchanged; small task-specific negative/proxy evidence must not
  be generalized to ARC superiority or language capability.
