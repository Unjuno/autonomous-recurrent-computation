# H06/R05/R12 gradient balancing vs conflict projection v1 (test of first-principles prediction P4) — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**15** (5 arms ×3 fresh seeds); prior cumulative ledger2,666 -> **2,681**
(no fixed cap).

## Scope (first-principles note P4, `notes/FIRST_PRINCIPLES_2026_12_18.md`)

The exploratory diagnostic and v10 found final task gradients positively
aligned (cosAB +.288 under joint training, −.159 sequential). P4 predicts:
if cos(gA,gB) > 0, conflict projection (PCGrad-style) should NOT help, while
per-task gradient *magnitude balancing* should help, because the failure is
magnitude domination rather than sign conflict. This v1 tests P4 directly on
the joint balanced protocol of v10 with fresh data/seeds. Synthetic proxy
only; no broad H06/R05/R12/H16/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026130400`; model seeds `2026130401..0403`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  Shared basis `b=[.5u²,.5v²,.5uv]`; TaskA order_easy `[0.5u,0.5v,0.25(u+v)]`
  at read steps2/4/6; TaskB static mixer
  `[[0.9,-0.3,0.2],[0.35,1.0,0.1],[-0.2,0.25,0.95]]`. Torch core width14,
  horizon6, fixed readout, task-channel input, no sync/aux module (plain ARC
  core, 196-param W only), Adam lr0.001, batch32, clip1.0, gate all3 outputs
  NMSE≤0.01 per task, CPU single thread per run (6 parallel workers).
- Protocol: **5,000 updates**, each update draws one TaskA and one TaskB
  minibatch, computes `gA = d lossA/dW` and `gB = d lossB/dW` separately
  (torch.autograd.grad), combines per arm, assigns `W.grad`, Adam step.
  TaskA evaluated after update 3,000 (matching v10's Phase1 checkpoint).
- Arms (5×3=15):
  - `PLAIN_AVG` (reference): `g=0.5 gA+0.5 gB`.
  - `PCGRAD`: if `gA·gB<0`, symmetric projection
    `gA'=gA−(gA·gB/||gB||²)gB`, `gB'=gB−(gA·gB/||gA||²)gA`; else unchanged;
    then average.
  - `GRAD_BALANCE`: `g=0.5 gA/||gA||+0.5 gB/||gB||` (equal-norm; Adam is
    scale-invariant).
  - `LOSS_NORM`: `g=0.5 gA/sA+0.5 gB/sB` with `sA,sB` EMA of task losses
    (init1.0, updated after use `s←0.9s+0.1 loss`).
  - `A_DOMINANT`: `g=(2/3)gA+(1/3)gB`.
- Final diagnostics (validation512): neuron-ablation profiles A/B, overlap,
  top4 Jaccard, effective neurons, temporal paths, w_l1_mass, effective rank,
  and at final W on train data `cos(gA,gB)`, smallest principal angle,
  `proj(gB on U_A4)`.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: Phase1 A pass count, final A/B test pass counts, both-task pass count (max3), medians A/B/combined test means, median cosAB, principal angle, overlap, effective neurons/paths, CPU.
- For each arm vs `PLAIN_AVG`: `both_pass_superior` iff both-task pass count > reference; `combined_lower` iff median combined < reference; `arm_supported` iff both.
- `H06_P4_PREDICTION_SUPPORTED` iff (`GRAD_BALANCE` or `LOSS_NORM` arm_supported) AND `PCGRAD` not arm_supported. `H06_GRADIENT_BALANCING_V1_SUPPORTED` iff P4 prediction supported; else `_NOT_SUPPORTED`. Per-arm verdicts `H06GB_{ARM}_SUPPORTED`/`_NOT_SUPPORTED`; descriptive cosAB reported. No threshold changes after outcomes.

## Limits

Synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch core width14 horizon6 196-param W, 5,000 joint updates, 5 arms×3 fresh seeds, 6 parallel CPU workers; identical per-task sample counts across arms (both tasks every update); single-neuron ablation/boundary and one-point gradient diagnostics only; verifier replays full training trajectories; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06gb_freeze.py`, `src/h06gb_runner.py`,
`src/h06gb_archive_manifest.py`, `src/h06gb_verify.py`,
config `configs/h06_gradient_balancing_v1.json`,
`experiments/h06_gradient_balancing_v1/`,
`reports/H06_GRADIENT_BALANCING_V1.md`.
