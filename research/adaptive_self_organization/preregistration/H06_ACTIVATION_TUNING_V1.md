# H06/R05/R12 activation x learning-rate tuning on the 2:1 replay protocol v1 (GPU)

Status: fixed before training. Date: 2026-12-19. 18 new learning attempts (6 arms x 3 seeds); prior ledger 3,373 -> 3,391. User-authorized no-fixed-cap phase; GPU (RTX 3080 Laptop, CUDA 12.4) authorized.

## Scope

The user asked to tune the activation function and hyperparameters and to use the GPU. This v1 keeps the supported 2:1 replay schedule on the three-task protocol at width 56 and sweeps activation {phi (base), tanh, gelu} x learning rate {0.001, 0.003}.

## Frozen model and protocol

- Fresh data seed 2026134800; model seeds 2026134801..4803.
- Three quadratic-basis tasks A->B->C at 2,000 updates each (10 blocks x200); width 56; activation variants via `CoupledActivationARC` (phi base / tanh / gelu); 2:1 replay draws A x2 (Phase2), A x2 + B x1 (Phase3), averaged.
- Training on GPU when available (`torch.cuda.is_available()`), with deterministic algorithms enabled; the numpy kernel is used only for evaluation metrics on CPU.
- Adam lr per arm, batch32, clip1.0, gate .01, seeds as above.
- Arms (6x3=18): `PHI_LR001` (reference), `PHI_LR003`, `TANH_LR001`, `TANH_LR003`, `GELU_LR001`, `GELU_LR003`.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: A/B/C test pass counts, all-three pass count, medians A/B/C/combined test means, CPU/GPU time.
- `tuning_improves` iff the supported arm with the lowest median combined has median combined < reference combined AND all-three pass count >= reference.
- `H06_ACTIVATION_TUNING_V1_SUPPORTED` iff tuning_improves; else `_NOT_SUPPORTED` (overall verdict). Best arm reported.
- No threshold changes after outcomes.

## Limits

Synthetic three-task quadratic proxy, width56, 6 arms x 3 seeds, 6,000 updates per run, GPU authorized; activation variants replace only the nonlinearity; replay-based verifier (replays through the frozen implementation with deterministic settings); single width; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06tune_freeze.py`, `src/h06tune_runner.py`, `src/h06tune_archive_manifest.py`, `src/h06tune_verify.py`, config `configs/h06_activation_tuning_v1.json`, `experiments/h06_activation_tuning_v1/`, `reports/H06_ACTIVATION_TUNING_V1.md`.
