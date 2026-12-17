# R17/H15 multi-architecture function-count acquisition-scaling pilot v1 — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered bounded pilot under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**27** (3 architectures ×3 function counts ×3 fresh seeds); prior cumulative
ledger2,189 -> **2,216** (no fixed cap).

## Scope

Prior `r17_function_count_scaling_v1` varied ARC width and K=1/2/3 outputs and
found narrow monotone first-gate increases with K. This v1 adds architecture
comparison on a fresh dataset/seeds: ARC_N28 vs GRU_H16 vs 2-layer Transformer
d16 for K=1/2/3 simultaneously acquired polynomial outputs, measuring first-
gate updates, final test quality, params/MAC and CPU. Synthetic nested
polynomial proxy only; no scaling-law/function-sharing theorem, language,
circuit-sharing or final-target claim.

## Frozen task and models

- Fresh data seed `2026127800`; fresh model seeds `2026127801..7803`. Raw
  uniform[-1,1]^2 train2048/val512/test2048. Base targets
  `[0.5u²,0.5uv,0.5u³]`; for K=1/2/3 acquire first K targets at active output
  times `[1]`, `[1,3]`, `[1,3,5]`. Horizon6,batch32,6000 updates, gradient
  norm clip1.0, evaluation every250 updates, gate all K validation outputs
  NMSE<=0.01, CPU single thread. Dataset raw SHA256 in pre-run manifest.
- Models (3 architectures ×K1/2/3 ×3 seeds=27 runs), fixed lr0.003 (prior H15
  tuned studies selected LR0030 for polynomial GRU/TF; ARC uses0.001 per K1 A2
  prior convention):
  - `ARC_N28`: K1 A2 width28, params1008, analytic MAC/example6*28²=4704,
    lr0.001, fixed-phi adaptive kernel.
  - `GRU_H16`: `GRUBaseline(hidden16,horizon6)` with 3 active outputs sliced to
    first K, lr0.003, params977, analytic MAC/example5,235.
  - `TF2L_D16`: `Transformer2LBaseline(d_model16,nhead2,ff32,nlayers2)` with
    3 active outputs sliced to firstK, lr0.003, params4609, analytic
    MAC/example24,816.
- For each run record first validation-gate update (0 if initial, censored
  value6001 if never), full validation history every250, final validation/test
  per-output NMSE/mean/pass, params/MAC, checkpoint and CPU.
- Pre-run manifest hashes prereg/config/scripts/models/kernel/core/dataset;
  checkpoints/records external with archive manifest; independent verifier
  replays all27 deterministic training trajectories from seeds/masked minibatch
  RNG, checks histories/first-gate/final checkpoints and metrics, recomputes
  summary, criteria, slopes, verdict and ledger.

## Frozen criteria and verdicts

- Summary per architecture×K over3 seeds: final validation/test pass count,
  median final test/val mean NMSE, median first-gate update value
  (censored=6001), gated/censored counts, params/MAC, CPU.
- `quality_all_configs` true iff all9 architecture×K configurations have final
  test pass count3/3.
- `function_count_monotone` true iff for each architecture, median first-gate
  value is nondecreasing K1<=K2<=K3.
- Verdict `R17_ARCH_FUNCTION_COUNT_ACQUISITION_SUPPORTED` iff both true; else
  `R17_ARCH_FUNCTION_COUNT_ACQUISITION_NOT_SUPPORTED`.
- Descriptive slopes log median first-gate vs logK per architecture; K=3
  cross-architecture medians for first-gate update, final test mean NMSE,
  params/MAC/CPU reported. No threshold changes after outcomes.

## Limits

One hierarchical synthetic polynomial task,3 architectures fixed at one size
each with fixed prior-selected lr, K1/2/3 outputs,3 fresh seeds,6000 updates,
250-update gate resolution, CPU only; nested targets confound K with target
identity/difficulty; NumPy-vs-PyTorch CPU timing confounded; descriptive
3-point/few-grid slopes cannot establish scaling laws or sharing-rate/movement
costs. Broad R17/H15 and all final targets remain NOT_VERIFIED.

## Artifacts

`src/h17m_freeze.py`, `src/h17m_runner.py`, `src/h17m_archive_manifest.py`,
`src/h17m_verify.py`, config `configs/r17_multiarch_function_scaling_v1.json`,
`experiments/r17_multiarch_function_scaling_v1/`,
`reports/R17_MULTIARCH_FUNCTION_SCALING_V1.md`.
