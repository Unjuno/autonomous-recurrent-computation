# H06/R05/R12 width x learning-rate sweep under the 2:1 replay protocol v1 — preregistration

Status: fixed before training. Date 2026-12-20 Asia/Tokyo. New separately
preregistered bounded study under the user-authorized no-fixed-cap phase (local
PC free; GPU authorized). Bounded new learning attempts **18** (6 arms x 3
fresh seeds); prior cumulative ledger 3,433 -> **3,451** (no fixed cap).

## Scope

An earlier exploratory, non-ledgered scratch sweep (three seeds, h06vs data)
suggested the replay-condition optimum was not at the committed width-56 /
lr-0.003 configuration and that width effects are non-monotone and
learning-rate dependent (width 112 x lr 0.01 collapsed). This study formally
tests width x learning-rate interaction under the 2:1 replay protocol with
fresh data and fresh model seeds, its own frozen manifest, archive and
independent verifier. Synthetic three-task quadratic proxy only; no
circuit-level, language/KV-cache/scaled-architecture, biological or broad
H06/R05/R12/final-target claim.

## Frozen task, model, data

- Fresh data seed `2026135200`; fresh model seeds `2026135201..5203`.
  Raw uniform[-1,1]^2 split train 2048, probe 512, validation 512, test 2048.
  Shared basis `b=[.5u^2,.5v^2,.5uv]`; TaskA/B/C mixers
  A `[[0.9,0.25,-0.15],[-0.15,1.0,0.3],[0.2,-0.2,0.95]]`,
  B `[[1.0,-0.25,0.2],[0.35,0.9,0.15],[-0.1,0.25,1.05]]`,
  C `[[0.85,0.3,0.25],[-0.2,0.95,-0.35],[0.15,0.2,1.0]]`; targets `b@M` at
  read steps `[2,4,6]` of horizon 6. Dataset raw SHA256 in the pre-run
  manifest.
- `CoupledActivationARC` width `w in {28,56,112}`, GELU activation, horizon 6,
  read steps `[2,4,6]`, fixed readout `(h[12]-h[13])/sqrt(2)`, task-channel
  input (A=0,B=1,C=2), dense self-connected `W`, one-shot input, synchronous
  updates. Params `w^2` (one dense W, no coefficients); analytic MAC per
  example `6*w^2`. Adam, batch
  32, clip 1.0, gate all three outputs NMSE <= 0.01 per task; GPU (CUDA) with
  deterministic-algorithm flags best effort; per-run CPU timing recorded.
- Protocol (same as the h06 activation-tuning study): Phase1 TaskA 2,000
  updates; then stage B and stage C, each 10 blocks x 200 updates (6,000
  updates total). In each stage-2/3 update, one current-task minibatch is
  followed by replay minibatches under the fixed 2:1 vector `[2,1]`:
  stage B replays TaskA twice; stage C replays TaskA twice and TaskB once;
  the optimizer applies the plain average over the (1+r) gradients.

## Frozen arms (6 x 3 fresh seeds = 18 runs)

`W28_LR003`, `W28_LR010`, `W56_LR003`, `W56_LR010`, `W112_LR003`,
`W112_LR010` (width from the arm name; learning rate 0.003 or 0.01; GELU;
2:1 replay). Reference arm `W56_LR003` is the currently committed usable
configuration. Test data are never used for choices; every arm runs all
6,000 updates with no early stopping.

## Frozen criteria and verdicts

- Summary per arm over 3 seeds: width, learning rate, activation, device,
  A/B/C test pass counts, all-three pass count, median A/B/C and combined
  test means, params, median CPU seconds.
- `best_arm` = arm with the lowest median combined test mean over all 18 runs
  (ties broken by the lexicographically smallest arm name).
- `tuning_improves` iff `best_arm` != `W56_LR003` AND
  median(combined, best_arm) < median(combined, W56_LR003) AND
  all-three pass count(best_arm) >= all-three pass count(W56_LR003).
- Descriptive (reported, not gate): whether the best width equals 56 and the
  best learning rate equals 0.003; width medians at each learning rate.
- Verdict `H06_WIDTH_LR_REPLAY_V1_SUPPORTED` iff `tuning_improves`, else
  `H06_WIDTH_LR_REPLAY_V1_NOT_SUPPORTED`; the optimum arm is reported either
  way. No threshold changes after outcomes.

## Limits

Synthetic shared-basis three-task quadratic proxy, one GELU coupled ARC core
per run, widths 28/56/112, two learning rates, 6,000 updates, 3 fresh seeds,
GPU training is not bitwise reproducible (documented in prior GPU studies;
verification is artifact/analysis based: pre-run hashes, archive hashes,
run grid, summary/criteria/verdict recomputation from records), probe-state
trace only; no circuit equivalence, cumulative-capability proof, unknown
primitives, language/KV-cache/scaled architecture, biological or broad
H06/R05/R12/final-target claim.

## Artifacts

`src/h06wl_freeze.py`, `src/h06wl_runner.py`,
`src/h06wl_archive_manifest.py`, `src/h06wl_verify.py`,
config `configs/h06_width_lr_replay_v1.json`,
`experiments/h06_width_lr_replay_v1/`, `reports/H06_WIDTH_LR_REPLAY_V1.md`.
